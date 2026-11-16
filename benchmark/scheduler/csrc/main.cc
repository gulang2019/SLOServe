// Serial-batch scheduling of request chains, after Li, Wen and Wei,
// "Improved algorithms for single machine serial-batch scheduling to minimize
// makespan and maximum cost" (arXiv:2503.23273), Section 4 (AUX2 / MAIN2):
// unbounded batch capacity, strict precedence, cost = lateness.
//
// Every request is a chain of jobs: one prefill job for all outstanding prompt
// tokens, then one job per decode token. A batch costs
//   a + sum over its jobs of (g + b*c + d*p + e*c*p + f*c*c)
// with p past tokens and c tokens computed by the job, so `a` is the setup
// time and the remainder is the job's processing time.

#include <algorithm>
#include <cstddef>
#include <limits>
#include <unordered_map>
#include <vector>

struct Request {
    size_t id;
    int n_computed_tokens;
    int n_prompt_tokens;
    int n_total_tokens;  // prompt + output - 1: the first output token comes from prefill
    double ttft_ddl;     // absolute deadline of the first output token
    double tpot;         // output token k (0-based) is due at ttft_ddl + k * tpot
    int horizon;         // plan at most this many jobs of the request; <= 0 plans all
};

struct PerfModel {
    double a, b, d, e, f, g;

    double job_time(int past, int current) const {
        return g + b * current + d * past + e * current * past + f * (double)current * current;
    }
};

typedef std::unordered_map<size_t, int> Batch;  // request id -> tokens to compute
typedef std::vector<Batch> Schedule;            // batches in execution order

namespace {

struct Job {
    size_t request;   // index into the request vector
    int n_tokens;
    double p;         // processing time
    double due;       // relative to now
    bool has_pred;    // the predecessor, if any, is the previous job in the vector
};

struct Solver {
    double setup;
    std::vector<Job> jobs;
    // ord[j] = i: job j cannot go into a batch with index above i, where
    // batches are indexed 1..N and the non-empty ones are the last ones.
    std::vector<int> ord;
    std::vector<int> cnt, start, members;
    std::vector<double> C;  // completion time of each batch index
    int lo;                 // first non-empty batch index

    // Steps 2 and 3 of AUX2: batch i holds the jobs with ordinal i.
    void build() {
        const int N = jobs.size();
        std::fill(cnt.begin(), cnt.end(), 0);
        lo = N;
        for (int j = 0; j < N; ++j) {
            ++cnt[ord[j]];
            lo = std::min(lo, ord[j]);
        }
        start[lo] = 0;
        for (int i = lo; i <= N; ++i) start[i + 1] = start[i] + cnt[i];
        std::vector<int> next(start.begin(), start.end());
        std::vector<double> load(N + 2, 0.0);
        for (int j = 0; j < N; ++j) {
            members[next[ord[j]]++] = j;
            load[ord[j]] += jobs[j].p;
        }
        C[lo - 1] = 0.0;
        for (int i = lo; i <= N; ++i) C[i] = C[i - 1] + (cnt[i] ? setup + load[i] : 0.0);
    }

    // AUX2: tighten ord until the induced schedule has max lateness < y.
    // Returns false if no such schedule exists (ord is then meaningless).
    bool aux(double y) {
        const int N = jobs.size();
        for (;;) {
            build();
            bool moved = false;
            const int first = std::max(1, lo - 1);
            for (int i = N; i >= lo; --i) {
                for (int m = start[i]; m < start[i + 1]; ++m) {
                    const int j = members[m];
                    const double due = jobs[j].due;
                    int k = i;
                    if (!(C[i] - due < y)) {
                        // Largest index whose batch completes early enough.
                        auto it = std::partition_point(
                            C.begin() + first, C.begin() + i,
                            [&](double c) { return c - due < y; });
                        k = int(it - C.begin()) - 1;
                        if (k < first) return false;
                    }
                    k = std::min(k, ord[j]);
                    if (k < 1) return false;
                    if (k == i) continue;
                    ord[j] = k;
                    ++cnt[k];
                    if (--cnt[i] == 0) return false;
                    moved = true;
                    if (jobs[j].has_pred) ord[j - 1] = std::min(ord[j - 1], k - 1);
                }
            }
            if (!moved) return true;
        }
    }

    double max_lateness() const {
        double worst = -std::numeric_limits<double>::infinity();
        for (size_t j = 0; j < jobs.size(); ++j)
            worst = std::max(worst, C[ord[j]] - jobs[j].due);
        return worst;
    }
};

}  // namespace

// MAIN2, walking the Pareto front from the shortest schedule towards the one
// with the least maximum lateness. It stops at the first schedule whose
// maximum lateness is <= lmax_target, which is the shortest such schedule; if
// the target is unreachable it returns the schedule minimizing maximum
// lateness. The default target minimizes maximum lateness outright.
Schedule schedule(
    const std::vector<Request>& requests,
    const PerfModel& perf,
    double now,
    double lmax_target = -std::numeric_limits<double>::infinity(),
    double* lmax = nullptr
) {
    Solver solver;
    solver.setup = perf.a;
    std::vector<Job>& jobs = solver.jobs;
    std::vector<int> chain_len;
    for (size_t r = 0; r < requests.size(); ++r) {
        const Request& req = requests[r];
        const size_t begin = jobs.size();
        int computed = req.n_computed_tokens;
        while (computed < req.n_total_tokens &&
               (req.horizon <= 0 || jobs.size() - begin < (size_t)req.horizon)) {
            const int n = std::max(1, req.n_prompt_tokens - computed);
            const int k = computed + n - req.n_prompt_tokens;  // output token produced
            jobs.push_back({r, n, perf.job_time(computed, n),
                            req.ttft_ddl + k * req.tpot - now, jobs.size() > begin});
            computed += n;
        }
        chain_len.push_back(jobs.size() - begin);
    }
    const int N = jobs.size();
    if (lmax) *lmax = -std::numeric_limits<double>::infinity();
    if (N == 0) return Schedule();

    // Natural initial ordinals: the last job of every chain may go last.
    solver.ord.resize(N);
    for (int j = 0, r = 0; r < (int)chain_len.size(); ++r)
        for (int pos = 0; pos < chain_len[r]; ++pos, ++j)
            solver.ord[j] = N - (chain_len[r] - 1 - pos);
    solver.cnt.resize(N + 2);
    solver.start.resize(N + 2);
    solver.members.resize(N);
    solver.C.resize(N + 2);

    std::vector<int> best;
    double y = std::numeric_limits<double>::infinity();
    while (solver.aux(y)) {
        best = solver.ord;
        y = solver.max_lateness();
        if (y <= lmax_target) break;
    }
    if (lmax) *lmax = y;

    const int lo = *std::min_element(best.begin(), best.end());
    Schedule result(N - lo + 1);
    for (int j = 0; j < N; ++j)
        result[best[j] - lo][requests[jobs[j].request].id] = jobs[j].n_tokens;
    return result;
}
