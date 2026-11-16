// Python binding for the serial-batch planner in main.cc.
#include <array>
#include <tuple>
#include <utility>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "main.cc"

PYBIND11_MODULE(serial_batch_C, m) {
    m.def("schedule",
          [](const std::vector<std::tuple<size_t, int, int, int, double, double, int>>& rows,
             const std::array<double, 6>& coefficients, double now, double lmax_target) {
              std::vector<Request> requests;
              for (const auto& row : rows)
                  requests.push_back({std::get<0>(row), std::get<1>(row), std::get<2>(row),
                                      std::get<3>(row), std::get<4>(row), std::get<5>(row),
                                      std::get<6>(row)});
              const PerfModel perf = {coefficients[0], coefficients[1], coefficients[2],
                                      coefficients[3], coefficients[4], coefficients[5]};
              double lmax;
              Schedule plan = schedule(requests, perf, now, lmax_target, &lmax);
              return std::make_pair(plan, lmax);
          },
          "schedule(requests, (a, b, d, e, f, g), now, lmax_target) -> (batches, max lateness).\n"
          "A request is (id, n_computed_tokens, n_prompt_tokens, n_total_tokens, ttft_ddl, tpot, horizon);\n"
          "a batch maps request id to the number of tokens to compute.");
}
