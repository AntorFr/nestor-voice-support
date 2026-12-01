// Resident grammar decoder for wake verification / alignment.
//
// Loads the acoustic model, i-vector extractor, and ALL of the verifier's
// decoding graphs once, then decodes wav files on demand: one wav path per
// stdin line, one result line per graph on stdout.
//
// The point of handling every graph in one process is that the acoustic model
// is then evaluated ONCE per utterance instead of once per graph. The four
// verifier graphs score the same audio against different grammars, so the
// nnet3 forward pass -- about 95 ms of a 1.4 s window on a Pi 4 -- was being
// done four times over identical input. Here a single feature pipeline feeds a
// single decodable, and the graph searches share it.
//
//   verify_decoderd [options] <final.mdl> <tag> <HCLG.fst> <word_boundary.int|-> ...
//
// with the last three arguments repeated once per graph.
//
// Protocol (line oriented):
//   stdin:  <wav-path>                     -- every graph
//           <tag>,<tag>,...\t<wav-path>    -- only those graphs, in that order
//   stdout: exactly one line per graph decoded, in the order they were asked
//           for (the order they were given, when the whole line is a path):
//             OK <tag> <total_best_path_cost> <n_output_frames> [wordid:beg:end ...]
//             ERR <tag> <message>
//   "READY" is printed once after loading. Word times are in OUTPUT frames
//   (multiply by 0.01 * frame-subsampling-factor for seconds); word ids map
//   through the graph's words.txt. Word alignment entries are only produced
//   for graphs given a word_boundary.int file.
//
// How the work is shared out:
//
//   * One thread runs the feature pipeline and the acoustic model, and hands
//     each frame's log-likelihoods to one search thread per graph as soon as
//     it has them. The searches are independent of each other, so they run
//     side by side; the request takes about as long as the slowest of them.
//     On a Home Assistant Green (4x Cortex-A55) one okay nabu window took a
//     median 283 ms this way against 565 ms in two processes of two graphs
//     each, searched in turn on the frames as they came.
//
//   * Each search keeps only its best path (Kaldi's FasterDecoder), not a
//     lattice: the result is that path's cost and word alignment, which a
//     lattice only arrives at after determinizing it. Costs and alignments
//     came out identical to the lattice decoder's on every window measured.
//
//   * Selecting a subset is exactly equivalent to a process started with only
//     those graphs: the acoustic pass is shared the same way, and silence
//     weighting falls back to the first graph asked for when the one named by
//     --silence-weighting-graph is not among them. That matters because the
//     weighting drives the i-vector, so a different graph driving it moves
//     every score.
//
//   * Each graph keeps its OWN decoder config. They share the acoustic model,
//     not the search: --max-active must not apply to the confusable graph,
//     whose whole job is to find a rival hypothesis that capping prunes away.
//     --uncapped-graphs names the exceptions, and --uncapped-max-active and
//     --uncapped-beam give them their own. (Getting this wrong is not subtle
//     in its effect but is silent in its symptoms: it halves the confusable
//     margin and accepts false positives.)
//
//   * i-vector silence weighting needs a decoder traceback, and there is now
//     one feature stream rather than four, so --silence-weighting-graph picks
//     which graph drives it (default: the first). That graph is searched with
//     a lattice decoder, which has a traceback to give, on the thread running
//     the acoustic model, since the weighting feeds back into the features.
//     With the shipped model this turns out not to matter -- the config
//     carries no silence weighting, so the choice is inert -- but it is there
//     if a model enables it.
//
// Costs/alignments are otherwise equivalent to the subprocess pipeline
// (online2-wav-nnet3-latgen-faster | lattice-1best | lattice-align-words |
// lattice-best-path / nbest-to-ctm) with the same options.

#include <algorithm>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "decoder/decodable-matrix.h"
#include "decoder/faster-decoder.h"
#include "feat/wave-reader.h"
#include "fstext/kaldi-fst-io.h"
#include "lat/determinize-lattice-pruned.h"
#include "lat/lattice-functions.h"
#include "lat/word-align-lattice.h"
#include "nnet3/decodable-online-looped.h"
#include "nnet3/nnet-utils.h"
#include "online2/online-endpoint.h"
#include "online2/online-nnet2-feature-pipeline.h"
#include "online2/online-nnet3-decoding.h"

namespace {

using namespace kaldi;

struct Graph {
  std::string tag;
  fst::Fst<fst::StdArc> *fst = nullptr;
  WordBoundaryInfo *word_boundary = nullptr;
  // Per-graph, because max_active must differ: see --uncapped-graphs.
  LatticeFasterDecoderConfig opts;
};

void BestPathCost(const CompactLattice &best_path, double *total_cost,
                  int64 *n_frames);

// One graph's search for one request: FasterDecoder, which keeps only the
// best path, except for the graph driving silence weighting, which needs the
// lattice decoder's traceback.
struct Search {
  const Graph *graph = nullptr;
  std::unique_ptr<FasterDecoder> best;
  std::unique_ptr<LatticeFasterOnlineDecoder> lattice;

  void Start(const Graph &g, bool with_lattice) {
    graph = &g;
    if (with_lattice) {
      // (fst, config): borrows the FST. The (config, FST*) overload takes
      // ownership, which would delete a graph we reuse every turn.
      lattice.reset(new LatticeFasterOnlineDecoder(*g.fst, g.opts));
      lattice->InitDecoding();
    } else {
      FasterDecoderOptions opts;
      opts.beam = g.opts.beam;
      opts.max_active = g.opts.max_active;
      opts.min_active = g.opts.min_active;
      opts.beam_delta = g.opts.beam_delta;
      opts.hash_ratio = g.opts.hash_ratio;
      best.reset(new FasterDecoder(*g.fst, opts));
      best->InitDecoding();
    }
  }

  // Every frame the decodable has ready.
  void Advance(DecodableInterface *decodable) {
    if (best) {
      best->AdvanceDecoding(decodable);
    } else {
      lattice->AdvanceDecoding(decodable);
    }
  }

  // The result line, as the client reads it.
  std::string Result(const TransitionModel &trans_model) {
    const Graph &g = *graph;
    CompactLattice best_path;
    if (best) {
      if (best->NumFramesDecoded() == 0) {
        return "ERR " + g.tag + " no frames decoded";
      }
      Lattice path;
      best->GetBestPath(&path, true /* use_final_probs */);
      if (g.word_boundary != nullptr) {
        // Word alignment wants an epsilon-free compact lattice, which is what
        // determinizing gives (cheap: there is one path). The path as it
        // comes has input epsilons, and WordAlignLattice would log a warning
        // about them on every decode.
        CompactLattice clat;
        DeterminizeLatticePhonePrunedWrapper(trans_model, &path,
                                             g.opts.lattice_beam, &clat,
                                             g.opts.det_opts);
        if (clat.NumStates() == 0) {
          return "ERR " + g.tag + " empty lattice";
        }
        CompactLatticeShortestPath(clat, &best_path);
      } else {
        ConvertLattice(path, &best_path);
      }
    } else {
      lattice->FinalizeDecoding();
      if (lattice->NumFramesDecoded() == 0) {
        return "ERR " + g.tag + " no frames decoded";
      }
      Lattice raw_lat;
      lattice->GetRawLattice(&raw_lat, true /* end_of_utterance */);
      CompactLattice clat;
      DeterminizeLatticePhonePrunedWrapper(trans_model, &raw_lat,
                                           g.opts.lattice_beam, &clat,
                                           g.opts.det_opts);
      if (clat.NumStates() == 0) {
        return "ERR " + g.tag + " empty lattice";
      }
      CompactLatticeShortestPath(clat, &best_path);
    }
    if (best_path.NumStates() == 0) {
      return "ERR " + g.tag + " empty best path";
    }

    double total_cost = 0.0;
    int64 n_frames = 0;
    BestPathCost(best_path, &total_cost, &n_frames);

    std::ostringstream out;
    out << "OK " << g.tag << " " << total_cost << " " << n_frames;
    if (g.word_boundary != nullptr) {
      CompactLattice aligned;
      if (WordAlignLattice(best_path, trans_model, *g.word_boundary,
                           0 /* max_states: no limit */, &aligned)) {
        std::vector<int32> words, times, lengths;
        if (CompactLatticeToWordAlignment(aligned, &words, &times, &lengths)) {
          for (size_t i = 0; i < words.size(); i++) {
            if (words[i] == 0) {
              continue;  // <eps> / silence gap
            }
            out << " " << words[i] << ":" << times[i] << ":"
                << (times[i] + lengths[i]);
          }
        }
      }
    }
    return out.str();
  }
};

// Log-likelihood rows, from the thread running the acoustic model to one
// search thread.
class Rows {
 public:
  void Push(const Matrix<BaseFloat> &rows) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      queue_.emplace_back(rows);
    }
    ready_.notify_one();
  }

  void Finish() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      finished_ = true;
    }
    ready_.notify_one();
  }

  // The next rows; false once finished and drained.
  bool Pop(Matrix<BaseFloat> *rows) {
    std::unique_lock<std::mutex> lock(mutex_);
    ready_.wait(lock, [this] { return !queue_.empty() || finished_; });
    if (queue_.empty()) {
      return false;
    }
    rows->Swap(&queue_.front());
    queue_.pop_front();
    return true;
  }

 private:
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<Matrix<BaseFloat>> queue_;
  bool finished_ = false;
};

// Split a comma-separated option value.
std::vector<std::string> SplitCommas(const std::string &value) {
  std::vector<std::string> out;
  std::string item;
  std::istringstream stream(value);
  while (std::getline(stream, item, ',')) {
    if (!item.empty()) {
      out.push_back(item);
    }
  }
  return out;
}

// Total graph+acoustic cost and frame count of a linear best path, matching
// what lattice-best-path reports.
void BestPathCost(const CompactLattice &best_path, double *total_cost,
                  int64 *n_frames) {
  *total_cost = 0.0;
  *n_frames = 0;
  typedef CompactLatticeArc Arc;
  Arc::StateId state = best_path.Start();
  while (state != fst::kNoStateId) {
    const auto final_weight = best_path.Final(state);
    if (final_weight != CompactLatticeWeight::Zero()) {
      *total_cost +=
          final_weight.Weight().Value1() + final_weight.Weight().Value2();
      *n_frames += final_weight.String().size();
      break;
    }
    fst::ArcIterator<CompactLattice> aiter(best_path, state);
    if (aiter.Done()) {
      break;
    }
    const Arc &arc = aiter.Value();
    *total_cost += arc.weight.Weight().Value1() + arc.weight.Weight().Value2();
    *n_frames += arc.weight.String().size();
    state = arc.nextstate;
  }
}

}  // namespace

int main(int argc, char *argv[]) {
  using namespace kaldi;
  try {
    const char *usage =
        "Resident wake-verification decoder; see header comment.\n"
        "Usage: verify_decoderd [options] <nnet3-in> "
        "(<tag> <fst-in> <word-boundary-int|->)+\n";

    ParseOptions po(usage);
    OnlineNnet2FeaturePipelineConfig feature_opts;
    nnet3::NnetSimpleLoopedComputationOptions decodable_opts;
    LatticeFasterDecoderConfig decoder_opts;
    WordBoundaryInfoNewOpts word_boundary_opts;
    // unused, but online.conf carries --endpoint.* options and the shared
    // config file must parse
    OnlineEndpointConfig endpoint_opts;

    // Match online2-wav-nnet3-latgen-faster --online=true exactly: chunked
    // feeding + i-vector silence weighting. Skipping this shifts best-path
    // costs by several nats (measured), which is material against the
    // verifier's calibrated thresholds.
    BaseFloat chunk_length_secs = 0.18;
    std::string silence_weighting_graph;
    std::string uncapped_graphs;
    int32 uncapped_max_active = 0;
    BaseFloat uncapped_beam = 0;

    feature_opts.Register(&po);
    decodable_opts.Register(&po);
    decoder_opts.Register(&po);
    endpoint_opts.Register(&po);
    po.Register("chunk-length", &chunk_length_secs,
                "Length of audio chunks fed to the feature pipeline "
                "(matches the reference binary's default)");
    po.Register("silence-weighting-graph", &silence_weighting_graph,
                "Tag of the graph whose traceback drives i-vector silence "
                "weighting (default: the first graph given)");
    po.Register("uncapped-graphs", &uncapped_graphs,
                "Comma-separated graph tags that ignore --max-active. The "
                "confusable graph must be listed: capping the number of "
                "active states prunes the rival hypothesis it exists to find, "
                "which silently accepts false positives");
    po.Register("uncapped-max-active", &uncapped_max_active,
                "--max-active for the --uncapped-graphs instead of none (0: "
                "none). It has to be far above --max-active: the rival they "
                "look for scores worse than the wake phrase until it wins");
    po.Register("uncapped-beam", &uncapped_beam,
                "--beam for the --uncapped-graphs (0: --beam). Narrowing it "
                "lets near misses through, for the same reason");
    po.Read(argc, argv);

    if (po.NumArgs() < 4 || (po.NumArgs() - 1) % 3 != 0) {
      po.PrintUsage();
      return 1;
    }

    const std::string nnet3_rxfilename = po.GetArg(1);
    const int32 num_graphs = (po.NumArgs() - 1) / 3;

    OnlineNnet2FeaturePipelineInfo feature_info(feature_opts);

    TransitionModel trans_model;
    nnet3::AmNnetSimple am_nnet;
    {
      bool binary;
      Input ki(nnet3_rxfilename, &binary);
      trans_model.Read(ki.Stream(), binary);
      am_nnet.Read(ki.Stream(), binary);
      SetBatchnormTestMode(true, &(am_nnet.GetNnet()));
      SetDropoutTestMode(true, &(am_nnet.GetNnet()));
      nnet3::CollapseModel(nnet3::CollapseModelConfig(), &(am_nnet.GetNnet()));
    }
    nnet3::DecodableNnetSimpleLoopedInfo decodable_info(decodable_opts,
                                                        &am_nnet);

    const std::vector<std::string> uncapped = SplitCommas(uncapped_graphs);

    std::vector<Graph> graphs(num_graphs);
    int32 silence_weighting_index = 0;
    for (int32 g = 0; g < num_graphs; g++) {
      graphs[g].tag = po.GetArg(2 + 3 * g);
      graphs[g].opts = decoder_opts;
      if (std::find(uncapped.begin(), uncapped.end(), graphs[g].tag) !=
          uncapped.end()) {
        graphs[g].opts.max_active = uncapped_max_active > 0
                                        ? uncapped_max_active
                                        : std::numeric_limits<int32>::max();
        if (uncapped_beam > 0) {
          graphs[g].opts.beam = uncapped_beam;
        }
      }
      graphs[g].fst = fst::ReadFstKaldiGeneric(po.GetArg(3 + 3 * g));
      const std::string wb = po.GetArg(4 + 3 * g);
      if (wb != "-") {
        graphs[g].word_boundary =
            new WordBoundaryInfo(word_boundary_opts, wb);
      }
      if (!silence_weighting_graph.empty() &&
          graphs[g].tag == silence_weighting_graph) {
        silence_weighting_index = g;
      }
    }
    if (!silence_weighting_graph.empty() &&
        graphs[silence_weighting_index].tag != silence_weighting_graph) {
      KALDI_ERR << "--silence-weighting-graph=" << silence_weighting_graph
                << " does not name any of the graphs given";
    }

    std::cout << "READY" << std::endl;

    std::string request;
    while (std::getline(std::cin, request)) {
      if (request.empty()) {
        continue;
      }

      // "<tags>\t<wav-path>" asks for a subset; a bare path asks for all.
      std::string wav_path = request;
      std::vector<int32> selected;
      const std::string::size_type tab = request.find('\t');
      if (tab == std::string::npos) {
        for (int32 g = 0; g < num_graphs; g++) {
          selected.push_back(g);
        }
      } else {
        wav_path = request.substr(tab + 1);
        bool unknown = false;
        for (const std::string &tag : SplitCommas(request.substr(0, tab))) {
          int32 found = -1;
          for (int32 g = 0; g < num_graphs; g++) {
            if (graphs[g].tag == tag) {
              found = g;
              break;
            }
          }
          if (found < 0) {
            std::cout << "ERR " << tag << " unknown graph" << std::endl;
            unknown = true;
            break;
          }
          selected.push_back(found);
        }
        if (unknown) {
          continue;
        }
        if (selected.empty()) {
          std::cout << "ERR - no graphs asked for" << std::endl;
          continue;
        }
      }

      // The weighting drives the i-vector, so it has to come from a graph
      // that is actually being decoded; otherwise every score moves.
      int32 weighting_index = selected[0];
      for (int32 g : selected) {
        if (g == silence_weighting_index) {
          weighting_index = silence_weighting_index;
          break;
        }
      }

      std::vector<std::string> lines(selected.size());
      try {
        // NOTE: MFCC dither draws from the process-global rand() stream, so
        // consecutive requests see different dither than fresh subprocesses
        // would. Measured effect: <= ~0.45 total best-path cost (~0.02 lr
        // units) -- an order of magnitude below the verifier's decision
        // gaps, and the calibration data carries the same dither noise.
        WaveData wave_data;
        {
          Input ki(wav_path);
          wave_data.Read(ki.Stream());
        }
        SubVector<BaseFloat> data(wave_data.Data(), 0);
        const BaseFloat samp_freq = wave_data.SampFreq();

        OnlineNnet2FeaturePipeline feature_pipeline(feature_info);
        OnlineSilenceWeighting silence_weighting(
            trans_model, feature_info.silence_weighting_config,
            decodable_opts.frame_subsampling_factor);
        const bool weighting = silence_weighting.Active() &&
                               feature_pipeline.IvectorFeature() != nullptr;
        std::vector<std::pair<int32, BaseFloat>> delta_weights;

        // The graph driving silence weighting, if any, is searched here,
        // beside the acoustic model; every other one in a thread of its own.
        const size_t none = selected.size();
        size_t driver = none;
        std::vector<Search> searches(selected.size());
        for (size_t sel = 0; sel < selected.size(); sel++) {
          const bool drives = weighting && selected[sel] == weighting_index;
          if (drives) {
            driver = sel;
          }
          searches[sel].Start(graphs[selected[sel]], drives);
        }

        // ONE acoustic model pass for all the graphs.
        nnet3::DecodableNnetLoopedOnline acoustic(
            decodable_info, feature_pipeline.InputFeature(),
            feature_pipeline.IvectorFeature());
        const int32 num_pdfs = acoustic.NumIndices();

        std::vector<std::unique_ptr<Rows>> feeds(selected.size());
        std::vector<std::thread> threads;
        auto finish = [&]() {
          for (auto &feed : feeds) {
            if (feed) {
              feed->Finish();
            }
          }
          for (auto &thread : threads) {
            if (thread.joinable()) {
              thread.join();
            }
          }
        };

        try {
          for (size_t sel = 0; sel < selected.size(); sel++) {
            if (sel == driver) {
              continue;
            }
            feeds[sel].reset(new Rows());
            threads.emplace_back([&, sel] {
              try {
                DecodableMatrixMappedOffset frames(trans_model);
                Matrix<BaseFloat> rows;
                while (feeds[sel]->Pop(&rows)) {
                  frames.AcceptLoglikes(&rows, 0);
                  searches[sel].Advance(&frames);
                }
                frames.InputIsFinished();
                searches[sel].Advance(&frames);
                lines[sel] = searches[sel].Result(trans_model);
              } catch (const std::exception &e) {
                lines[sel] = "ERR " + graphs[selected[sel]].tag + " " + e.what();
              }
            });
          }

          std::unique_ptr<DecodableMatrixMappedOffset> driver_frames;
          if (driver != none) {
            driver_frames.reset(new DecodableMatrixMappedOffset(trans_model));
          }
          int32 chunk_length =
              static_cast<int32>(samp_freq * chunk_length_secs);
          if (chunk_length <= 0) {
            chunk_length = data.Dim();
          }
          int32 sent = 0;
          int32 samp_offset = 0;
          while (samp_offset < data.Dim()) {
            int32 num_samp =
                std::min<int32>(chunk_length, data.Dim() - samp_offset);
            SubVector<BaseFloat> wave_part(data, samp_offset, num_samp);
            feature_pipeline.AcceptWaveform(samp_freq, wave_part);
            samp_offset += num_samp;
            if (samp_offset == data.Dim()) {
              feature_pipeline.InputFinished();
            }
            if (weighting) {
              silence_weighting.ComputeCurrentTraceback(
                  *searches[driver].lattice);
              silence_weighting.GetDeltaWeights(
                  feature_pipeline.NumFramesReady(), &delta_weights);
              feature_pipeline.IvectorFeature()->UpdateFrameWeights(
                  delta_weights);
            }
            // The looped computation answers frames in order only, so they
            // are all read here, once, and handed on as rows.
            const int32 ready = acoustic.NumFramesReady();
            if (ready > sent) {
              Matrix<BaseFloat> rows(ready - sent, num_pdfs, kUndefined);
              for (int32 frame = sent; frame < ready; frame++) {
                for (int32 pdf = 0; pdf < num_pdfs; pdf++) {
                  // Indices are one-based: pdf-id + 1.
                  rows(frame - sent, pdf) =
                      acoustic.LogLikelihood(frame, pdf + 1);
                }
              }
              sent = ready;
              for (auto &feed : feeds) {
                if (feed) {
                  feed->Push(rows);
                }
              }
              if (driver_frames) {
                driver_frames->AcceptLoglikes(&rows, 0);
                searches[driver].Advance(driver_frames.get());
              }
            }
          }
          if (driver_frames) {
            driver_frames->InputIsFinished();
            searches[driver].Advance(driver_frames.get());
            lines[driver] = searches[driver].Result(trans_model);
          }
        } catch (...) {
          finish();
          throw;
        }
        finish();
      } catch (const std::exception &e) {
        // The acoustic pass or the request itself failed, so whatever the
        // searches made of the frames they got is no result.
        for (size_t sel = 0; sel < selected.size(); sel++) {
          lines[sel] = "ERR " + graphs[selected[sel]].tag + " " + e.what();
        }
      }

      // Always exactly one line per graph asked for, so the client can read a
      // fixed number of lines without a terminator.
      for (size_t sel = 0; sel < selected.size(); sel++) {
        if (lines[sel].empty()) {
          lines[sel] = "ERR " + graphs[selected[sel]].tag + " no result";
        }
        std::cout << lines[sel] << "\n";
      }
      std::cout << std::flush;
    }

    for (int32 g = 0; g < num_graphs; g++) {
      delete graphs[g].word_boundary;
      delete graphs[g].fst;
    }
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
