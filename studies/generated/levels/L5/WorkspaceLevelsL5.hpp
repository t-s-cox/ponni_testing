#pragma once
// Generated deterministically by PONNI kokkos_nn. Do not edit.

#include "ponni.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

namespace ponni::generated {

template <class Scalar = float,
          class ExecutionSpace = Kokkos::DefaultExecutionSpace,
          class MemorySpace = typename ExecutionSpace::memory_space>
class WorkspaceLevelsL5 {
public:
  static_assert(std::is_same_v<Scalar,float> || std::is_same_v<Scalar,double>,
                "GeneratedModel Scalar must be float or double");
  int static constexpr num_inputs = 12;
  int static constexpr num_outputs = 4;
  int static constexpr sample_local_workspace_elements = 36;
  int static constexpr storage_parameter_elements = 2227;
  int static constexpr learned_parameter_elements = 2227;
  int static constexpr stored_scalar_code = 1;
  int static constexpr stored_scalar_bytes = 4;
  using scalar_type = Scalar;
  static_assert(Kokkos::is_execution_space_v<ExecutionSpace>,
                "GeneratedModel ExecutionSpace must be a Kokkos execution space");
  static_assert(Kokkos::is_memory_space_v<MemorySpace>,
                "GeneratedModel MemorySpace must be a Kokkos memory space");
  static_assert(Kokkos::SpaceAccessibility<ExecutionSpace,MemorySpace>::accessible,
                "GeneratedModel ExecutionSpace cannot access its MemorySpace");
  using execution_space = ExecutionSpace;
  using memory_space = MemorySpace;
  using InputView = Kokkos::View<Scalar**,Kokkos::LayoutRight,MemorySpace>;
  using OutputView = Kokkos::View<Scalar**,Kokkos::LayoutRight,MemorySpace>;
  using ParameterView = Kokkos::View<Scalar*,Kokkos::LayoutRight,MemorySpace>;
  using HalfParameterView =
      Kokkos::View<Kokkos::Experimental::half_t*,Kokkos::LayoutRight,MemorySpace>;

private:
  ParameterView parameters_;
  HalfParameterView half_parameters_;
  bool weights_loaded_ = storage_parameter_elements == 0;

  static std::vector<ponni::PonniTensorSpec> weight_specs() {
    return {
      {"dense_0_bias","F32",{20},0},
      {"dense_0_weight","F32",{20,12},20},
      {"dense_10_bias","F32",{6},260},
      {"dense_10_weight","F32",{6,30},266},
      {"dense_13_bias","F32",{25},446},
      {"dense_13_weight","F32",{25,12},471},
      {"dense_15_bias","F32",{6},771},
      {"dense_15_weight","F32",{6,25},777},
      {"dense_17_bias","F32",{6},927},
      {"dense_17_weight","F32",{6,25},933},
      {"dense_20_bias","F32",{6},1083},
      {"dense_20_weight","F32",{6,25},1089},
      {"dense_25_bias","F32",{12},1239},
      {"dense_25_weight","F32",{12,6},1251},
      {"dense_27_bias","F32",{4},1323},
      {"dense_27_weight","F32",{4,12},1327},
      {"dense_2_bias","F32",{10},1375},
      {"dense_2_weight","F32",{10,20},1385},
      {"dense_4_bias","F32",{6},1585},
      {"dense_4_weight","F32",{6,10},1591},
      {"dense_6_bias","F32",{30},1651},
      {"dense_6_weight","F32",{30,12},1681},
      {"dense_8_bias","F32",{6},2041},
      {"dense_8_weight","F32",{6,30},2047},
    };
  }

  static std::string model_fingerprint() { return "fnv1a64:c7b6ecdcfcea5bac"; }

  KOKKOS_INLINE_FUNCTION
  static int parameter_storage_index(int index) {
    if (index < 240) return 20 + index - 0;
    if (index < 260) return 0 + index - 240;
    if (index < 460) return 1385 + index - 260;
    if (index < 470) return 1375 + index - 460;
    if (index < 530) return 1591 + index - 470;
    if (index < 536) return 1585 + index - 530;
    if (index < 896) return 1681 + index - 536;
    if (index < 926) return 1651 + index - 896;
    if (index < 1106) return 2047 + index - 926;
    if (index < 1112) return 2041 + index - 1106;
    if (index < 1292) return 266 + index - 1112;
    if (index < 1298) return 260 + index - 1292;
    if (index < 1598) return 471 + index - 1298;
    if (index < 1623) return 446 + index - 1598;
    if (index < 1773) return 777 + index - 1623;
    if (index < 1779) return 771 + index - 1773;
    if (index < 1929) return 933 + index - 1779;
    if (index < 1935) return 927 + index - 1929;
    if (index < 2085) return 1089 + index - 1935;
    if (index < 2091) return 1083 + index - 2085;
    if (index < 2163) return 1251 + index - 2091;
    if (index < 2175) return 1239 + index - 2163;
    if (index < 2223) return 1327 + index - 2175;
    if (index < 2227) return 1323 + index - 2223;
    Kokkos::abort("GeneratedModel learned parameter index is out of range");
    return 0;
  }

  template <class InputViewType>
  static int checked_batch_size(InputViewType const & inputs) {
    std::size_t const batch_size = inputs.extent(1);
    if (batch_size > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
      Kokkos::abort("GeneratedModel batch extent exceeds the generated 32-bit index range");
    }
    return static_cast<int>(batch_size);
  }

  KOKKOS_INLINE_FUNCTION static Scalar apply_relu(Scalar value) {
    return value > static_cast<Scalar>(0) ? value : static_cast<Scalar>(0);
  }

  KOKKOS_INLINE_FUNCTION static Scalar apply_sigmoid(Scalar value) {
    if (value >= static_cast<Scalar>(0)) {
      return static_cast<Scalar>(1) / (static_cast<Scalar>(1) + Kokkos::exp(-value));
    }
    Scalar const exp_value = Kokkos::exp(value);
    return exp_value / (static_cast<Scalar>(1) + exp_value);
  }

  KOKKOS_INLINE_FUNCTION static Scalar apply_tanh(Scalar value) { return Kokkos::tanh(value); }

  KOKKOS_INLINE_FUNCTION static Scalar apply_round(Scalar value) {
    if (!Kokkos::isfinite(value) || value == static_cast<Scalar>(0)) return value;
    Scalar const lower = Kokkos::floor(value);
    Scalar const fraction = value - lower;
    if (fraction < static_cast<Scalar>(0.5)) return lower;
    if (fraction > static_cast<Scalar>(0.5)) return lower + static_cast<Scalar>(1);
    Scalar const half_lower = lower * static_cast<Scalar>(0.5);
    return Kokkos::floor(half_lower) == half_lower ? lower : lower + static_cast<Scalar>(1);
  }

  KOKKOS_INLINE_FUNCTION static Scalar apply_sign(Scalar value) {
    if (Kokkos::isnan(value)) return value;
    if (value > static_cast<Scalar>(0)) return static_cast<Scalar>(1);
    if (value < static_cast<Scalar>(0)) return static_cast<Scalar>(-1);
    return static_cast<Scalar>(0);
  }

  KOKKOS_INLINE_FUNCTION static Scalar apply_leaky_relu(Scalar value, Scalar alpha) {
    return value >= static_cast<Scalar>(0) ? value : alpha * value;
  }

  KOKKOS_INLINE_FUNCTION static Scalar apply_elu(Scalar value, Scalar alpha) {
    return value >= static_cast<Scalar>(0) ? value : alpha * (Kokkos::exp(value) - static_cast<Scalar>(1));
  }

  KOKKOS_INLINE_FUNCTION static Scalar apply_gelu(Scalar value, bool approximate) {
    if (approximate) {
      Scalar constexpr factor = static_cast<Scalar>(0.7978845608028654);
      return static_cast<Scalar>(0.5) * value *
             (static_cast<Scalar>(1) + Kokkos::tanh(factor *
              (value + static_cast<Scalar>(0.044715) * value * value * value)));
    }
    return static_cast<Scalar>(0.5) * value *
           (static_cast<Scalar>(1) + Kokkos::erf(value * static_cast<Scalar>(0.7071067811865475)));
  }

  KOKKOS_INLINE_FUNCTION static Scalar apply_silu(Scalar value) { return value * apply_sigmoid(value); }

  KOKKOS_INLINE_FUNCTION static Scalar apply_softplus(Scalar value) {
    Scalar const magnitude = Kokkos::abs(value);
    return (value > static_cast<Scalar>(0) ? value : static_cast<Scalar>(0)) +
           Kokkos::log(static_cast<Scalar>(1) + Kokkos::exp(-magnitude));
  }

  KOKKOS_INLINE_FUNCTION static Scalar apply_hard_sigmoid(Scalar value, Scalar alpha, Scalar beta) {
    Scalar const transformed = alpha * value + beta;
    if (transformed < static_cast<Scalar>(0)) return static_cast<Scalar>(0);
    return transformed > static_cast<Scalar>(1) ? static_cast<Scalar>(1) : transformed;
  }

  KOKKOS_INLINE_FUNCTION static Scalar apply_hard_swish(Scalar value) {
    return value * apply_hard_sigmoid(value, static_cast<Scalar>(1.0 / 6.0), static_cast<Scalar>(0.5));
  }

  KOKKOS_INLINE_FUNCTION static Scalar apply_mish(Scalar value) {
    return value * Kokkos::tanh(apply_softplus(value));
  }

public:
  WorkspaceLevelsL5() = default;

  static constexpr int get_num_parameters() { return learned_parameter_elements; }

  bool weights_loaded() const { return weights_loaded_; }

  bool load_weights(std::string const & path, std::string * error = nullptr) {
    ponni::PonniFile file;
    if (!file.load(path,error)) return false;
    auto const specs = weight_specs();
    if (!file.validate(specs,model_fingerprint(),error)) return false;
    Kokkos::View<Scalar*,Kokkos::LayoutRight,Kokkos::HostSpace>
        host_parameters("generated_parameters_host",storage_parameter_elements);
    Kokkos::View<Kokkos::Experimental::half_t*,Kokkos::LayoutRight,Kokkos::HostSpace>
        host_half_parameters("generated_half_parameters_host",storage_parameter_elements);
    for (auto const & spec : specs) {
      auto const * tensor = file.find(spec.name);
      std::size_t elements = 1;
      for (std::size_t dimension : spec.shape) elements *= dimension;
      unsigned char const * bytes = file.tensor_data(*tensor);
      for (std::size_t i = 0; i < elements; i++) {
        auto const stored_value = ponni::detail::read_scalar<float>(
            bytes + i * stored_scalar_bytes);
        std::size_t const target = spec.source_element_offset + i;
        host_parameters(target) = static_cast<Scalar>(stored_value);
        host_half_parameters(target) = Kokkos::Experimental::cast_to_half(static_cast<float>(stored_value));
      }
    }
    parameters_ = ParameterView("generated_parameters", storage_parameter_elements);
    half_parameters_ = HalfParameterView("generated_half_parameters", storage_parameter_elements);
    Kokkos::deep_copy(parameters_, host_parameters);
    Kokkos::deep_copy(half_parameters_, host_half_parameters);
    weights_loaded_ = true;
    return true;
  }

  bool save_parameters(std::string const & path, std::string * error = nullptr) const {
    auto fail = [&](std::string const & message) {
      if (error != nullptr) *error = message;
      return false;
    };
    if (!weights_loaded()) return fail("generated model parameters are not loaded");
    auto const host_parameters = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), parameters_);
    std::vector<float> stored(storage_parameter_elements);
    for (int i = 0; i < storage_parameter_elements; i++) {
      stored[i] = static_cast<float>(host_parameters(i));
    }
    return ponni::write_ponni_file(path,weight_specs(),model_fingerprint(),stored.data(),error,"generated");
  }

  template <class RefreshExecutionSpace = execution_space>
  void refresh_half_parameters(RefreshExecutionSpace const & execution = RefreshExecutionSpace()) {
    static_assert(Kokkos::is_execution_space_v<RefreshExecutionSpace>,
                  "refresh_half_parameters requires a Kokkos execution space");
    static_assert(Kokkos::SpaceAccessibility<RefreshExecutionSpace,MemorySpace>::accessible,
                  "refresh_half_parameters execution space cannot access the model parameter memory space");
    if (!weights_loaded()) {
      Kokkos::abort("GeneratedModel::refresh_half_parameters called before load_weights");
    }
    ParameterView const parameters = parameters_;
    HalfParameterView const half_parameters = half_parameters_;
    Kokkos::parallel_for(
        "GeneratedModel::refresh_half_parameters",
        Kokkos::RangePolicy<RefreshExecutionSpace>(execution, 0, storage_parameter_elements),
        KOKKOS_LAMBDA(int i) {
          half_parameters(i) = Kokkos::Experimental::cast_to_half(static_cast<float>(parameters(i)));
        });
  }

  template <class ParameterViewType>
  void get_parameters(ParameterViewType const & destination) const {
    static_assert(Kokkos::is_view_v<ParameterViewType>, "get_parameters requires a Kokkos::View");
    static_assert(ParameterViewType::rank == 1, "get_parameters requires a rank-one Kokkos::View");
    static_assert(ponni::is_layout_right_view_v<ParameterViewType>,
                  "GeneratedModel parameter Views must use Kokkos::LayoutRight");
    using ParameterScalar = typename ParameterViewType::non_const_value_type;
    using DestinationMemorySpace = typename ParameterViewType::memory_space;
    using DestinationExecutionSpace = typename DestinationMemorySpace::execution_space;
    static_assert(std::is_same_v<ParameterScalar,float> || std::is_same_v<ParameterScalar,double>,
                  "get_parameters destination scalar must be float or double");
    static_assert(!std::is_const_v<typename ParameterViewType::value_type>,
                  "get_parameters destination must be writable");
    static_assert(Kokkos::SpaceAccessibility<DestinationExecutionSpace,DestinationMemorySpace>::accessible,
                  "get_parameters destination execution space cannot access its memory space");
    if (!weights_loaded()) Kokkos::abort("GeneratedModel::get_parameters called before load_weights");
    if (destination.extent(0) != static_cast<std::size_t>(get_num_parameters())) {
      Kokkos::abort("GeneratedModel::get_parameters destination extent is incorrect");
    }
    Kokkos::View<Scalar*,MemorySpace> learned_parameters(
        "generated_get_parameters_device", learned_parameter_elements);
    ParameterView const parameters = parameters_;
    execution_space const model_execution;
    Kokkos::parallel_for(
        "GeneratedModel::gather_parameters",
        Kokkos::RangePolicy<execution_space>(model_execution, 0, learned_parameter_elements),
        KOKKOS_LAMBDA(int i) { learned_parameters(i) = parameters(parameter_storage_index(i)); });
    model_execution.fence("GeneratedModel::get_parameters gather");
    Kokkos::View<Scalar*,DestinationMemorySpace> converted_parameters(
        "generated_get_parameters_converted", learned_parameter_elements);
    Kokkos::deep_copy(converted_parameters, learned_parameters);
    DestinationExecutionSpace const destination_execution;
    Kokkos::parallel_for(
        "GeneratedModel::get_parameters",
        Kokkos::RangePolicy<DestinationExecutionSpace>(destination_execution, 0, learned_parameter_elements),
        KOKKOS_LAMBDA(int i) { destination(i) = static_cast<ParameterScalar>(converted_parameters(i)); });
    destination_execution.fence("GeneratedModel::get_parameters conversion");
  }

  template <class ParameterViewType,
            class SourceExecutionSpace = typename ParameterViewType::memory_space::execution_space>
  void set_parameters(ParameterViewType const & source,
                      SourceExecutionSpace const & execution = SourceExecutionSpace()) {
    static_assert(Kokkos::is_view_v<ParameterViewType>, "set_parameters requires a Kokkos::View");
    static_assert(ParameterViewType::rank == 1, "set_parameters requires a rank-one Kokkos::View");
    static_assert(ponni::is_layout_right_view_v<ParameterViewType>,
                  "GeneratedModel parameter Views must use Kokkos::LayoutRight");
    using ParameterScalar = typename ParameterViewType::non_const_value_type;
    using SourceMemorySpace = typename ParameterViewType::memory_space;
    static_assert(std::is_same_v<ParameterScalar,float> || std::is_same_v<ParameterScalar,double>,
                  "set_parameters source scalar must be float or double");
    static_assert(Kokkos::is_execution_space_v<SourceExecutionSpace>,
                  "set_parameters requires a Kokkos execution space");
    static_assert(Kokkos::SpaceAccessibility<SourceExecutionSpace,SourceMemorySpace>::accessible,
                  "set_parameters execution space cannot access the source memory space");
    if (!weights_loaded()) Kokkos::abort("GeneratedModel::set_parameters called before load_weights");
    if (source.extent(0) != static_cast<std::size_t>(get_num_parameters())) {
      Kokkos::abort("GeneratedModel::set_parameters source extent is incorrect");
    }
    Kokkos::View<Scalar*,SourceMemorySpace> converted_parameters(
        "generated_set_parameters_converted", learned_parameter_elements);
    Kokkos::parallel_for(
        "GeneratedModel::convert_set_parameters",
        Kokkos::RangePolicy<SourceExecutionSpace>(execution, 0, learned_parameter_elements),
        KOKKOS_LAMBDA(int i) { converted_parameters(i) = static_cast<Scalar>(source(i)); });
    execution.fence("GeneratedModel::set_parameters source conversion");
    Kokkos::View<Scalar*,MemorySpace> learned_parameters(
        "generated_set_parameters_device", learned_parameter_elements);
    Kokkos::deep_copy(learned_parameters, converted_parameters);
    ParameterView const parameters = parameters_;
    execution_space const model_execution;
    Kokkos::parallel_for(
        "GeneratedModel::scatter_parameters",
        Kokkos::RangePolicy<execution_space>(model_execution, 0, learned_parameter_elements),
        KOKKOS_LAMBDA(int i) { parameters(parameter_storage_index(i)) = learned_parameters(i); });
    refresh_half_parameters(model_execution);
    model_execution.fence("GeneratedModel::set_parameters update");
#if defined(KOKKOS_ENABLE_DEBUG)
    if (!parameters_are_finite()) Kokkos::abort("GeneratedModel::set_parameters received non-finite values");
#endif
  }

  bool parameters_are_finite() const {
    if (!weights_loaded()) return false;
    ParameterView const parameters = parameters_;
    int nonfinite_count = 0;
    Kokkos::parallel_reduce(
        "GeneratedModel::parameters_are_finite",
        Kokkos::RangePolicy<execution_space>(0, learned_parameter_elements),
        KOKKOS_LAMBDA(int i, int & count) {
          if (!Kokkos::isfinite(parameters(parameter_storage_index(i)))) count++;
        }, nonfinite_count);
    return nonfinite_count == 0;
  }

  bool parameters_synchronized() const {
    if (!weights_loaded()) return false;
    ParameterView const parameters = parameters_;
    HalfParameterView const half_parameters = half_parameters_;
    int mismatch_count = 0;
    Kokkos::parallel_reduce(
        "GeneratedModel::parameters_synchronized",
        Kokkos::RangePolicy<execution_space>(0, storage_parameter_elements),
        KOKKOS_LAMBDA(int i, int & count) {
          auto const expected = Kokkos::Experimental::cast_to_half(static_cast<float>(parameters(i)));
          if (static_cast<float>(half_parameters(i)) != static_cast<float>(expected)) count++;
        }, mismatch_count);
    return mismatch_count == 0;
  }

  KOKKOS_INLINE_FUNCTION
  void infer_one(ponni::SArray<Scalar,num_inputs> const & inputs,
                 ponni::SArray<Scalar,num_outputs> & outputs) const {
    Scalar workspace[36];
    {
      Scalar output_accumulator_0 = parameters_(1375 + 0);
      Scalar output_accumulator_1 = parameters_(1375 + 1);
      Scalar output_accumulator_2 = parameters_(1375 + 2);
      Scalar output_accumulator_3 = parameters_(1375 + 3);
      Scalar output_accumulator_4 = parameters_(1375 + 4);
      Scalar output_accumulator_5 = parameters_(1375 + 5);
      Scalar output_accumulator_6 = parameters_(1375 + 6);
      Scalar output_accumulator_7 = parameters_(1375 + 7);
      Scalar output_accumulator_8 = parameters_(1375 + 8);
      Scalar output_accumulator_9 = parameters_(1375 + 9);
      for (int ihidden = 0; ihidden < 20; ihidden++) {
        Scalar hidden = parameters_(0 + ihidden);
        for (int iinput = 0; iinput < 12; iinput++) {
          hidden += parameters_(20 + ihidden * 12 + iinput) * inputs(iinput);
        }
        hidden = apply_tanh(hidden);
        output_accumulator_0 += parameters_(1385 + 0 * 20 + ihidden) * hidden;
        output_accumulator_1 += parameters_(1385 + 1 * 20 + ihidden) * hidden;
        output_accumulator_2 += parameters_(1385 + 2 * 20 + ihidden) * hidden;
        output_accumulator_3 += parameters_(1385 + 3 * 20 + ihidden) * hidden;
        output_accumulator_4 += parameters_(1385 + 4 * 20 + ihidden) * hidden;
        output_accumulator_5 += parameters_(1385 + 5 * 20 + ihidden) * hidden;
        output_accumulator_6 += parameters_(1385 + 6 * 20 + ihidden) * hidden;
        output_accumulator_7 += parameters_(1385 + 7 * 20 + ihidden) * hidden;
        output_accumulator_8 += parameters_(1385 + 8 * 20 + ihidden) * hidden;
        output_accumulator_9 += parameters_(1385 + 9 * 20 + ihidden) * hidden;
      }
      workspace[0 + 0] = apply_tanh(output_accumulator_0);
      workspace[0 + 1] = apply_tanh(output_accumulator_1);
      workspace[0 + 2] = apply_tanh(output_accumulator_2);
      workspace[0 + 3] = apply_tanh(output_accumulator_3);
      workspace[0 + 4] = apply_tanh(output_accumulator_4);
      workspace[0 + 5] = apply_tanh(output_accumulator_5);
      workspace[0 + 6] = apply_tanh(output_accumulator_6);
      workspace[0 + 7] = apply_tanh(output_accumulator_7);
      workspace[0 + 8] = apply_tanh(output_accumulator_8);
      workspace[0 + 9] = apply_tanh(output_accumulator_9);
    }
    {
      for (int i = 0; i < 6; i++) {
        Scalar sum = parameters_(1585 + i);
        for (int j = 0; j < 10; j++) {
          sum += parameters_(1591 + i * 10 + j) * workspace[0 + j];
        }
        workspace[12 + i] = apply_tanh(sum);
      }
    }
    {
      Scalar output_accumulator_0 = parameters_(2041 + 0);
      Scalar output_accumulator_1 = parameters_(2041 + 1);
      Scalar output_accumulator_2 = parameters_(2041 + 2);
      Scalar output_accumulator_3 = parameters_(2041 + 3);
      Scalar output_accumulator_4 = parameters_(2041 + 4);
      Scalar output_accumulator_5 = parameters_(2041 + 5);
      for (int ihidden = 0; ihidden < 30; ihidden++) {
        Scalar hidden = parameters_(1651 + ihidden);
        for (int iinput = 0; iinput < 12; iinput++) {
          hidden += parameters_(1681 + ihidden * 12 + iinput) * inputs(iinput);
        }
        hidden = apply_tanh(hidden);
        output_accumulator_0 += parameters_(2047 + 0 * 30 + ihidden) * hidden;
        output_accumulator_1 += parameters_(2047 + 1 * 30 + ihidden) * hidden;
        output_accumulator_2 += parameters_(2047 + 2 * 30 + ihidden) * hidden;
        output_accumulator_3 += parameters_(2047 + 3 * 30 + ihidden) * hidden;
        output_accumulator_4 += parameters_(2047 + 4 * 30 + ihidden) * hidden;
        output_accumulator_5 += parameters_(2047 + 5 * 30 + ihidden) * hidden;
      }
      workspace[0 + 0] = apply_tanh(output_accumulator_0);
      workspace[0 + 1] = apply_tanh(output_accumulator_1);
      workspace[0 + 2] = apply_tanh(output_accumulator_2);
      workspace[0 + 3] = apply_tanh(output_accumulator_3);
      workspace[0 + 4] = apply_tanh(output_accumulator_4);
      workspace[0 + 5] = apply_tanh(output_accumulator_5);
    }
    {
      Scalar output_accumulator_0 = parameters_(260 + 0);
      Scalar output_accumulator_1 = parameters_(260 + 1);
      Scalar output_accumulator_2 = parameters_(260 + 2);
      Scalar output_accumulator_3 = parameters_(260 + 3);
      Scalar output_accumulator_4 = parameters_(260 + 4);
      Scalar output_accumulator_5 = parameters_(260 + 5);
      for (int ihidden = 0; ihidden < 30; ihidden++) {
        Scalar hidden = parameters_(1651 + ihidden);
        for (int iinput = 0; iinput < 12; iinput++) {
          hidden += parameters_(1681 + ihidden * 12 + iinput) * inputs(iinput);
        }
        hidden = apply_tanh(hidden);
        output_accumulator_0 += parameters_(266 + 0 * 30 + ihidden) * hidden;
        output_accumulator_1 += parameters_(266 + 1 * 30 + ihidden) * hidden;
        output_accumulator_2 += parameters_(266 + 2 * 30 + ihidden) * hidden;
        output_accumulator_3 += parameters_(266 + 3 * 30 + ihidden) * hidden;
        output_accumulator_4 += parameters_(266 + 4 * 30 + ihidden) * hidden;
        output_accumulator_5 += parameters_(266 + 5 * 30 + ihidden) * hidden;
      }
      workspace[6 + 0] = apply_tanh(output_accumulator_0);
      workspace[6 + 1] = apply_tanh(output_accumulator_1);
      workspace[6 + 2] = apply_tanh(output_accumulator_2);
      workspace[6 + 3] = apply_tanh(output_accumulator_3);
      workspace[6 + 4] = apply_tanh(output_accumulator_4);
      workspace[6 + 5] = apply_tanh(output_accumulator_5);
    }
    {
      Scalar output_accumulator_0 = parameters_(771 + 0);
      Scalar output_accumulator_1 = parameters_(771 + 1);
      Scalar output_accumulator_2 = parameters_(771 + 2);
      Scalar output_accumulator_3 = parameters_(771 + 3);
      Scalar output_accumulator_4 = parameters_(771 + 4);
      Scalar output_accumulator_5 = parameters_(771 + 5);
      for (int ihidden = 0; ihidden < 25; ihidden++) {
        Scalar hidden = parameters_(446 + ihidden);
        for (int iinput = 0; iinput < 12; iinput++) {
          hidden += parameters_(471 + ihidden * 12 + iinput) * inputs(iinput);
        }
        hidden = apply_tanh(hidden);
        output_accumulator_0 += parameters_(777 + 0 * 25 + ihidden) * hidden;
        output_accumulator_1 += parameters_(777 + 1 * 25 + ihidden) * hidden;
        output_accumulator_2 += parameters_(777 + 2 * 25 + ihidden) * hidden;
        output_accumulator_3 += parameters_(777 + 3 * 25 + ihidden) * hidden;
        output_accumulator_4 += parameters_(777 + 4 * 25 + ihidden) * hidden;
        output_accumulator_5 += parameters_(777 + 5 * 25 + ihidden) * hidden;
      }
      workspace[18 + 0] = apply_tanh(output_accumulator_0);
      workspace[18 + 1] = apply_tanh(output_accumulator_1);
      workspace[18 + 2] = apply_tanh(output_accumulator_2);
      workspace[18 + 3] = apply_tanh(output_accumulator_3);
      workspace[18 + 4] = apply_tanh(output_accumulator_4);
      workspace[18 + 5] = apply_tanh(output_accumulator_5);
    }
    {
      Scalar output_accumulator_0 = parameters_(927 + 0);
      Scalar output_accumulator_1 = parameters_(927 + 1);
      Scalar output_accumulator_2 = parameters_(927 + 2);
      Scalar output_accumulator_3 = parameters_(927 + 3);
      Scalar output_accumulator_4 = parameters_(927 + 4);
      Scalar output_accumulator_5 = parameters_(927 + 5);
      for (int ihidden = 0; ihidden < 25; ihidden++) {
        Scalar hidden = parameters_(446 + ihidden);
        for (int iinput = 0; iinput < 12; iinput++) {
          hidden += parameters_(471 + ihidden * 12 + iinput) * inputs(iinput);
        }
        hidden = apply_tanh(hidden);
        output_accumulator_0 += parameters_(933 + 0 * 25 + ihidden) * hidden;
        output_accumulator_1 += parameters_(933 + 1 * 25 + ihidden) * hidden;
        output_accumulator_2 += parameters_(933 + 2 * 25 + ihidden) * hidden;
        output_accumulator_3 += parameters_(933 + 3 * 25 + ihidden) * hidden;
        output_accumulator_4 += parameters_(933 + 4 * 25 + ihidden) * hidden;
        output_accumulator_5 += parameters_(933 + 5 * 25 + ihidden) * hidden;
      }
      workspace[24 + 0] = apply_tanh(output_accumulator_0);
      workspace[24 + 1] = apply_tanh(output_accumulator_1);
      workspace[24 + 2] = apply_tanh(output_accumulator_2);
      workspace[24 + 3] = apply_tanh(output_accumulator_3);
      workspace[24 + 4] = apply_tanh(output_accumulator_4);
      workspace[24 + 5] = apply_tanh(output_accumulator_5);
    }
    {
      Scalar output_accumulator_0 = parameters_(1083 + 0);
      Scalar output_accumulator_1 = parameters_(1083 + 1);
      Scalar output_accumulator_2 = parameters_(1083 + 2);
      Scalar output_accumulator_3 = parameters_(1083 + 3);
      Scalar output_accumulator_4 = parameters_(1083 + 4);
      Scalar output_accumulator_5 = parameters_(1083 + 5);
      for (int ihidden = 0; ihidden < 25; ihidden++) {
        Scalar hidden = parameters_(446 + ihidden);
        for (int iinput = 0; iinput < 12; iinput++) {
          hidden += parameters_(471 + ihidden * 12 + iinput) * inputs(iinput);
        }
        hidden = apply_tanh(hidden);
        output_accumulator_0 += parameters_(1089 + 0 * 25 + ihidden) * hidden;
        output_accumulator_1 += parameters_(1089 + 1 * 25 + ihidden) * hidden;
        output_accumulator_2 += parameters_(1089 + 2 * 25 + ihidden) * hidden;
        output_accumulator_3 += parameters_(1089 + 3 * 25 + ihidden) * hidden;
        output_accumulator_4 += parameters_(1089 + 4 * 25 + ihidden) * hidden;
        output_accumulator_5 += parameters_(1089 + 5 * 25 + ihidden) * hidden;
      }
      workspace[30 + 0] = apply_tanh(output_accumulator_0);
      workspace[30 + 1] = apply_tanh(output_accumulator_1);
      workspace[30 + 2] = apply_tanh(output_accumulator_2);
      workspace[30 + 3] = apply_tanh(output_accumulator_3);
      workspace[30 + 4] = apply_tanh(output_accumulator_4);
      workspace[30 + 5] = apply_tanh(output_accumulator_5);
    }
    {
      for (int i = 0; i < 6; i++) {
        Scalar const region_value_0_0 = (workspace[18 + i] + workspace[24 + i]);
        Scalar const region_value_0_1 = (region_value_0_0 + workspace[30 + i]);
        Scalar const region_value_1_0 = (workspace[0 + i] + workspace[6 + i]);
        Scalar const region_value_1_1 = (workspace[12 + i] + region_value_1_0);
        Scalar const region_value_1_2 = (region_value_1_1 + region_value_0_1);
        workspace[18 + i] = region_value_1_2;
      }
    }
    {
      Scalar output_accumulator_0 = parameters_(1323 + 0);
      Scalar output_accumulator_1 = parameters_(1323 + 1);
      Scalar output_accumulator_2 = parameters_(1323 + 2);
      Scalar output_accumulator_3 = parameters_(1323 + 3);
      for (int ihidden = 0; ihidden < 12; ihidden++) {
        Scalar hidden = parameters_(1239 + ihidden);
        for (int iinput = 0; iinput < 6; iinput++) {
          hidden += parameters_(1251 + ihidden * 6 + iinput) * workspace[18 + iinput];
        }
        hidden = apply_tanh(hidden);
        output_accumulator_0 += parameters_(1327 + 0 * 12 + ihidden) * hidden;
        output_accumulator_1 += parameters_(1327 + 1 * 12 + ihidden) * hidden;
        output_accumulator_2 += parameters_(1327 + 2 * 12 + ihidden) * hidden;
        output_accumulator_3 += parameters_(1327 + 3 * 12 + ihidden) * hidden;
      }
      outputs(0) = output_accumulator_0;
      outputs(1) = output_accumulator_1;
      outputs(2) = output_accumulator_2;
      outputs(3) = output_accumulator_3;
    }
  }

  template <class InputViewType, class OutputViewType>
  void infer_batch(InputViewType const & inputs, OutputViewType const & outputs) const {
    static_assert(Kokkos::is_view_v<InputViewType> && InputViewType::rank == 2,
                  "GeneratedModel input must be a rank-two Kokkos::View");
    static_assert(Kokkos::is_view_v<OutputViewType> && OutputViewType::rank == 2,
                  "GeneratedModel output must be a rank-two Kokkos::View");
    static_assert(ponni::is_layout_right_view_v<InputViewType> &&
                  ponni::is_layout_right_view_v<OutputViewType>,
                  "GeneratedModel inference Views must use Kokkos::LayoutRight");
    static_assert(!std::is_const_v<typename OutputViewType::value_type>,
                  "GeneratedModel output View must be writable");
    static_assert(Kokkos::SpaceAccessibility<execution_space,typename InputViewType::memory_space>::accessible,
                  "GeneratedModel execution space cannot access the input View");
    static_assert(Kokkos::SpaceAccessibility<execution_space,typename OutputViewType::memory_space>::accessible,
                  "GeneratedModel execution space cannot access the output View");
#if defined(KOKKOS_ENABLE_DEBUG)
    if (!weights_loaded()) Kokkos::abort("GeneratedModel::infer_batch called before load_weights");
    if (inputs.extent(0) != num_inputs) Kokkos::abort("GeneratedModel input feature extent is incorrect");
    if (outputs.extent(0) != num_outputs) Kokkos::abort("GeneratedModel output feature extent is incorrect");
    if (inputs.extent(1) != outputs.extent(1)) Kokkos::abort("GeneratedModel batch extents differ");
#endif
    int const batch_size = checked_batch_size(inputs);
    if (batch_size == 0) Kokkos::abort("GeneratedModel::infer_batch requires a nonzero batch size");
    auto const input_view = inputs;
    auto const output_view = outputs;
    ParameterView const parameters = parameters_;
    Kokkos::parallel_for(
        "GeneratedModel::infer_batch",
        Kokkos::RangePolicy<execution_space>(0, batch_size),
        KOKKOS_LAMBDA(int ibatch) {
          ponni::SArray<Scalar,num_inputs> inputs;
          ponni::SArray<Scalar,num_outputs> outputs;
          for (int i = 0; i < num_inputs; i++) inputs(i) = input_view(i,ibatch);
          ParameterView const parameters_ = parameters;
          Scalar workspace[36];
          {
            Scalar output_accumulator_0 = parameters_(1375 + 0);
            Scalar output_accumulator_1 = parameters_(1375 + 1);
            Scalar output_accumulator_2 = parameters_(1375 + 2);
            Scalar output_accumulator_3 = parameters_(1375 + 3);
            Scalar output_accumulator_4 = parameters_(1375 + 4);
            Scalar output_accumulator_5 = parameters_(1375 + 5);
            Scalar output_accumulator_6 = parameters_(1375 + 6);
            Scalar output_accumulator_7 = parameters_(1375 + 7);
            Scalar output_accumulator_8 = parameters_(1375 + 8);
            Scalar output_accumulator_9 = parameters_(1375 + 9);
            for (int ihidden = 0; ihidden < 20; ihidden++) {
              Scalar hidden = parameters_(0 + ihidden);
              for (int iinput = 0; iinput < 12; iinput++) {
                hidden += parameters_(20 + ihidden * 12 + iinput) * inputs(iinput);
              }
              hidden = apply_tanh(hidden);
              output_accumulator_0 += parameters_(1385 + 0 * 20 + ihidden) * hidden;
              output_accumulator_1 += parameters_(1385 + 1 * 20 + ihidden) * hidden;
              output_accumulator_2 += parameters_(1385 + 2 * 20 + ihidden) * hidden;
              output_accumulator_3 += parameters_(1385 + 3 * 20 + ihidden) * hidden;
              output_accumulator_4 += parameters_(1385 + 4 * 20 + ihidden) * hidden;
              output_accumulator_5 += parameters_(1385 + 5 * 20 + ihidden) * hidden;
              output_accumulator_6 += parameters_(1385 + 6 * 20 + ihidden) * hidden;
              output_accumulator_7 += parameters_(1385 + 7 * 20 + ihidden) * hidden;
              output_accumulator_8 += parameters_(1385 + 8 * 20 + ihidden) * hidden;
              output_accumulator_9 += parameters_(1385 + 9 * 20 + ihidden) * hidden;
            }
            workspace[0 + 0] = apply_tanh(output_accumulator_0);
            workspace[0 + 1] = apply_tanh(output_accumulator_1);
            workspace[0 + 2] = apply_tanh(output_accumulator_2);
            workspace[0 + 3] = apply_tanh(output_accumulator_3);
            workspace[0 + 4] = apply_tanh(output_accumulator_4);
            workspace[0 + 5] = apply_tanh(output_accumulator_5);
            workspace[0 + 6] = apply_tanh(output_accumulator_6);
            workspace[0 + 7] = apply_tanh(output_accumulator_7);
            workspace[0 + 8] = apply_tanh(output_accumulator_8);
            workspace[0 + 9] = apply_tanh(output_accumulator_9);
          }
          {
            for (int i = 0; i < 6; i++) {
              Scalar sum = parameters_(1585 + i);
              for (int j = 0; j < 10; j++) {
                sum += parameters_(1591 + i * 10 + j) * workspace[0 + j];
              }
              workspace[12 + i] = apply_tanh(sum);
            }
          }
          {
            Scalar output_accumulator_0 = parameters_(2041 + 0);
            Scalar output_accumulator_1 = parameters_(2041 + 1);
            Scalar output_accumulator_2 = parameters_(2041 + 2);
            Scalar output_accumulator_3 = parameters_(2041 + 3);
            Scalar output_accumulator_4 = parameters_(2041 + 4);
            Scalar output_accumulator_5 = parameters_(2041 + 5);
            for (int ihidden = 0; ihidden < 30; ihidden++) {
              Scalar hidden = parameters_(1651 + ihidden);
              for (int iinput = 0; iinput < 12; iinput++) {
                hidden += parameters_(1681 + ihidden * 12 + iinput) * inputs(iinput);
              }
              hidden = apply_tanh(hidden);
              output_accumulator_0 += parameters_(2047 + 0 * 30 + ihidden) * hidden;
              output_accumulator_1 += parameters_(2047 + 1 * 30 + ihidden) * hidden;
              output_accumulator_2 += parameters_(2047 + 2 * 30 + ihidden) * hidden;
              output_accumulator_3 += parameters_(2047 + 3 * 30 + ihidden) * hidden;
              output_accumulator_4 += parameters_(2047 + 4 * 30 + ihidden) * hidden;
              output_accumulator_5 += parameters_(2047 + 5 * 30 + ihidden) * hidden;
            }
            workspace[0 + 0] = apply_tanh(output_accumulator_0);
            workspace[0 + 1] = apply_tanh(output_accumulator_1);
            workspace[0 + 2] = apply_tanh(output_accumulator_2);
            workspace[0 + 3] = apply_tanh(output_accumulator_3);
            workspace[0 + 4] = apply_tanh(output_accumulator_4);
            workspace[0 + 5] = apply_tanh(output_accumulator_5);
          }
          {
            Scalar output_accumulator_0 = parameters_(260 + 0);
            Scalar output_accumulator_1 = parameters_(260 + 1);
            Scalar output_accumulator_2 = parameters_(260 + 2);
            Scalar output_accumulator_3 = parameters_(260 + 3);
            Scalar output_accumulator_4 = parameters_(260 + 4);
            Scalar output_accumulator_5 = parameters_(260 + 5);
            for (int ihidden = 0; ihidden < 30; ihidden++) {
              Scalar hidden = parameters_(1651 + ihidden);
              for (int iinput = 0; iinput < 12; iinput++) {
                hidden += parameters_(1681 + ihidden * 12 + iinput) * inputs(iinput);
              }
              hidden = apply_tanh(hidden);
              output_accumulator_0 += parameters_(266 + 0 * 30 + ihidden) * hidden;
              output_accumulator_1 += parameters_(266 + 1 * 30 + ihidden) * hidden;
              output_accumulator_2 += parameters_(266 + 2 * 30 + ihidden) * hidden;
              output_accumulator_3 += parameters_(266 + 3 * 30 + ihidden) * hidden;
              output_accumulator_4 += parameters_(266 + 4 * 30 + ihidden) * hidden;
              output_accumulator_5 += parameters_(266 + 5 * 30 + ihidden) * hidden;
            }
            workspace[6 + 0] = apply_tanh(output_accumulator_0);
            workspace[6 + 1] = apply_tanh(output_accumulator_1);
            workspace[6 + 2] = apply_tanh(output_accumulator_2);
            workspace[6 + 3] = apply_tanh(output_accumulator_3);
            workspace[6 + 4] = apply_tanh(output_accumulator_4);
            workspace[6 + 5] = apply_tanh(output_accumulator_5);
          }
          {
            Scalar output_accumulator_0 = parameters_(771 + 0);
            Scalar output_accumulator_1 = parameters_(771 + 1);
            Scalar output_accumulator_2 = parameters_(771 + 2);
            Scalar output_accumulator_3 = parameters_(771 + 3);
            Scalar output_accumulator_4 = parameters_(771 + 4);
            Scalar output_accumulator_5 = parameters_(771 + 5);
            for (int ihidden = 0; ihidden < 25; ihidden++) {
              Scalar hidden = parameters_(446 + ihidden);
              for (int iinput = 0; iinput < 12; iinput++) {
                hidden += parameters_(471 + ihidden * 12 + iinput) * inputs(iinput);
              }
              hidden = apply_tanh(hidden);
              output_accumulator_0 += parameters_(777 + 0 * 25 + ihidden) * hidden;
              output_accumulator_1 += parameters_(777 + 1 * 25 + ihidden) * hidden;
              output_accumulator_2 += parameters_(777 + 2 * 25 + ihidden) * hidden;
              output_accumulator_3 += parameters_(777 + 3 * 25 + ihidden) * hidden;
              output_accumulator_4 += parameters_(777 + 4 * 25 + ihidden) * hidden;
              output_accumulator_5 += parameters_(777 + 5 * 25 + ihidden) * hidden;
            }
            workspace[18 + 0] = apply_tanh(output_accumulator_0);
            workspace[18 + 1] = apply_tanh(output_accumulator_1);
            workspace[18 + 2] = apply_tanh(output_accumulator_2);
            workspace[18 + 3] = apply_tanh(output_accumulator_3);
            workspace[18 + 4] = apply_tanh(output_accumulator_4);
            workspace[18 + 5] = apply_tanh(output_accumulator_5);
          }
          {
            Scalar output_accumulator_0 = parameters_(927 + 0);
            Scalar output_accumulator_1 = parameters_(927 + 1);
            Scalar output_accumulator_2 = parameters_(927 + 2);
            Scalar output_accumulator_3 = parameters_(927 + 3);
            Scalar output_accumulator_4 = parameters_(927 + 4);
            Scalar output_accumulator_5 = parameters_(927 + 5);
            for (int ihidden = 0; ihidden < 25; ihidden++) {
              Scalar hidden = parameters_(446 + ihidden);
              for (int iinput = 0; iinput < 12; iinput++) {
                hidden += parameters_(471 + ihidden * 12 + iinput) * inputs(iinput);
              }
              hidden = apply_tanh(hidden);
              output_accumulator_0 += parameters_(933 + 0 * 25 + ihidden) * hidden;
              output_accumulator_1 += parameters_(933 + 1 * 25 + ihidden) * hidden;
              output_accumulator_2 += parameters_(933 + 2 * 25 + ihidden) * hidden;
              output_accumulator_3 += parameters_(933 + 3 * 25 + ihidden) * hidden;
              output_accumulator_4 += parameters_(933 + 4 * 25 + ihidden) * hidden;
              output_accumulator_5 += parameters_(933 + 5 * 25 + ihidden) * hidden;
            }
            workspace[24 + 0] = apply_tanh(output_accumulator_0);
            workspace[24 + 1] = apply_tanh(output_accumulator_1);
            workspace[24 + 2] = apply_tanh(output_accumulator_2);
            workspace[24 + 3] = apply_tanh(output_accumulator_3);
            workspace[24 + 4] = apply_tanh(output_accumulator_4);
            workspace[24 + 5] = apply_tanh(output_accumulator_5);
          }
          {
            Scalar output_accumulator_0 = parameters_(1083 + 0);
            Scalar output_accumulator_1 = parameters_(1083 + 1);
            Scalar output_accumulator_2 = parameters_(1083 + 2);
            Scalar output_accumulator_3 = parameters_(1083 + 3);
            Scalar output_accumulator_4 = parameters_(1083 + 4);
            Scalar output_accumulator_5 = parameters_(1083 + 5);
            for (int ihidden = 0; ihidden < 25; ihidden++) {
              Scalar hidden = parameters_(446 + ihidden);
              for (int iinput = 0; iinput < 12; iinput++) {
                hidden += parameters_(471 + ihidden * 12 + iinput) * inputs(iinput);
              }
              hidden = apply_tanh(hidden);
              output_accumulator_0 += parameters_(1089 + 0 * 25 + ihidden) * hidden;
              output_accumulator_1 += parameters_(1089 + 1 * 25 + ihidden) * hidden;
              output_accumulator_2 += parameters_(1089 + 2 * 25 + ihidden) * hidden;
              output_accumulator_3 += parameters_(1089 + 3 * 25 + ihidden) * hidden;
              output_accumulator_4 += parameters_(1089 + 4 * 25 + ihidden) * hidden;
              output_accumulator_5 += parameters_(1089 + 5 * 25 + ihidden) * hidden;
            }
            workspace[30 + 0] = apply_tanh(output_accumulator_0);
            workspace[30 + 1] = apply_tanh(output_accumulator_1);
            workspace[30 + 2] = apply_tanh(output_accumulator_2);
            workspace[30 + 3] = apply_tanh(output_accumulator_3);
            workspace[30 + 4] = apply_tanh(output_accumulator_4);
            workspace[30 + 5] = apply_tanh(output_accumulator_5);
          }
          {
            for (int i = 0; i < 6; i++) {
              Scalar const region_value_0_0 = (workspace[18 + i] + workspace[24 + i]);
              Scalar const region_value_0_1 = (region_value_0_0 + workspace[30 + i]);
              Scalar const region_value_1_0 = (workspace[0 + i] + workspace[6 + i]);
              Scalar const region_value_1_1 = (workspace[12 + i] + region_value_1_0);
              Scalar const region_value_1_2 = (region_value_1_1 + region_value_0_1);
              workspace[18 + i] = region_value_1_2;
            }
          }
          {
            Scalar output_accumulator_0 = parameters_(1323 + 0);
            Scalar output_accumulator_1 = parameters_(1323 + 1);
            Scalar output_accumulator_2 = parameters_(1323 + 2);
            Scalar output_accumulator_3 = parameters_(1323 + 3);
            for (int ihidden = 0; ihidden < 12; ihidden++) {
              Scalar hidden = parameters_(1239 + ihidden);
              for (int iinput = 0; iinput < 6; iinput++) {
                hidden += parameters_(1251 + ihidden * 6 + iinput) * workspace[18 + iinput];
              }
              hidden = apply_tanh(hidden);
              output_accumulator_0 += parameters_(1327 + 0 * 12 + ihidden) * hidden;
              output_accumulator_1 += parameters_(1327 + 1 * 12 + ihidden) * hidden;
              output_accumulator_2 += parameters_(1327 + 2 * 12 + ihidden) * hidden;
              output_accumulator_3 += parameters_(1327 + 3 * 12 + ihidden) * hidden;
            }
            outputs(0) = output_accumulator_0;
            outputs(1) = output_accumulator_1;
            outputs(2) = output_accumulator_2;
            outputs(3) = output_accumulator_3;
          }
          for (int i = 0; i < num_outputs; i++) output_view(i,ibatch) = outputs(i);
        });
  }

  template <class InputViewType, class OutputViewType>
  void infer_batch_half2(InputViewType const & inputs, OutputViewType const & outputs) const {
    static_assert(Kokkos::is_view_v<InputViewType> && InputViewType::rank == 2,
                  "GeneratedModel input must be a rank-two Kokkos::View");
    static_assert(Kokkos::is_view_v<OutputViewType> && OutputViewType::rank == 2,
                  "GeneratedModel output must be a rank-two Kokkos::View");
    static_assert(ponni::is_layout_right_view_v<InputViewType> &&
                  ponni::is_layout_right_view_v<OutputViewType>,
                  "GeneratedModel inference Views must use Kokkos::LayoutRight");
    static_assert(!std::is_const_v<typename OutputViewType::value_type>,
                  "GeneratedModel output View must be writable");
    static_assert(Kokkos::SpaceAccessibility<execution_space,typename InputViewType::memory_space>::accessible,
                  "GeneratedModel execution space cannot access the input View");
    static_assert(Kokkos::SpaceAccessibility<execution_space,typename OutputViewType::memory_space>::accessible,
                  "GeneratedModel execution space cannot access the output View");
#if defined(KOKKOS_ENABLE_DEBUG)
    if (!weights_loaded()) Kokkos::abort("GeneratedModel::infer_batch_half2 called before load_weights");
    if (inputs.extent(0) != num_inputs) Kokkos::abort("GeneratedModel input feature extent is incorrect");
    if (outputs.extent(0) != num_outputs) Kokkos::abort("GeneratedModel output feature extent is incorrect");
    if (inputs.extent(1) != outputs.extent(1)) Kokkos::abort("GeneratedModel batch extents differ");
#endif
    int const batch_size = checked_batch_size(inputs);
    if (batch_size == 0) Kokkos::abort("GeneratedModel::infer_batch_half2 requires a nonzero batch size");
    auto const input_view = inputs;
    auto const output_view = outputs;
    HalfParameterView const half_weights = half_parameters_;
    int const pair_count = (batch_size + 1) / 2;
    Kokkos::parallel_for(
        "GeneratedModel::infer_batch_half2",
        Kokkos::RangePolicy<execution_space>(0, pair_count),
        KOKKOS_LAMBDA(int ipair) {
          int const ibatch = 2 * ipair;
          bool const has_high_lane = ibatch + 1 < batch_size;
          ponni::SArray<ponni::TwoHalf,num_inputs> inputs;
          ponni::SArray<ponni::TwoHalf,num_outputs> outputs;
          for (int i = 0; i < num_inputs; i++) {
            float const low = static_cast<float>(input_view(i,ibatch));
            float const high = has_high_lane ? static_cast<float>(input_view(i,ibatch + 1)) : 0.0f;
            inputs(i) = ponni::TwoHalf::from_floats(low, high);
          }
          ponni::TwoHalf workspace[36];
          {
            ponni::TwoHalf output_accumulator_0 = ponni::TwoHalf::splat(half_weights(1375 + 0));
            ponni::TwoHalf output_accumulator_1 = ponni::TwoHalf::splat(half_weights(1375 + 1));
            ponni::TwoHalf output_accumulator_2 = ponni::TwoHalf::splat(half_weights(1375 + 2));
            ponni::TwoHalf output_accumulator_3 = ponni::TwoHalf::splat(half_weights(1375 + 3));
            ponni::TwoHalf output_accumulator_4 = ponni::TwoHalf::splat(half_weights(1375 + 4));
            ponni::TwoHalf output_accumulator_5 = ponni::TwoHalf::splat(half_weights(1375 + 5));
            ponni::TwoHalf output_accumulator_6 = ponni::TwoHalf::splat(half_weights(1375 + 6));
            ponni::TwoHalf output_accumulator_7 = ponni::TwoHalf::splat(half_weights(1375 + 7));
            ponni::TwoHalf output_accumulator_8 = ponni::TwoHalf::splat(half_weights(1375 + 8));
            ponni::TwoHalf output_accumulator_9 = ponni::TwoHalf::splat(half_weights(1375 + 9));
            for (int ihidden = 0; ihidden < 20; ihidden++) {
              ponni::TwoHalf hidden = ponni::TwoHalf::splat(half_weights(0 + ihidden));
              for (int iinput = 0; iinput < 12; iinput++) {
                hidden = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(20 + ihidden * 12 + iinput)), inputs(iinput), hidden);
              }
              hidden = ponni::TwoHalf::tanh(hidden);
              output_accumulator_0 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(1385 + 0 * 20 + ihidden)), hidden, output_accumulator_0);
              output_accumulator_1 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(1385 + 1 * 20 + ihidden)), hidden, output_accumulator_1);
              output_accumulator_2 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(1385 + 2 * 20 + ihidden)), hidden, output_accumulator_2);
              output_accumulator_3 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(1385 + 3 * 20 + ihidden)), hidden, output_accumulator_3);
              output_accumulator_4 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(1385 + 4 * 20 + ihidden)), hidden, output_accumulator_4);
              output_accumulator_5 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(1385 + 5 * 20 + ihidden)), hidden, output_accumulator_5);
              output_accumulator_6 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(1385 + 6 * 20 + ihidden)), hidden, output_accumulator_6);
              output_accumulator_7 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(1385 + 7 * 20 + ihidden)), hidden, output_accumulator_7);
              output_accumulator_8 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(1385 + 8 * 20 + ihidden)), hidden, output_accumulator_8);
              output_accumulator_9 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(1385 + 9 * 20 + ihidden)), hidden, output_accumulator_9);
            }
            workspace[0 + 0] = ponni::TwoHalf::tanh(output_accumulator_0);
            workspace[0 + 1] = ponni::TwoHalf::tanh(output_accumulator_1);
            workspace[0 + 2] = ponni::TwoHalf::tanh(output_accumulator_2);
            workspace[0 + 3] = ponni::TwoHalf::tanh(output_accumulator_3);
            workspace[0 + 4] = ponni::TwoHalf::tanh(output_accumulator_4);
            workspace[0 + 5] = ponni::TwoHalf::tanh(output_accumulator_5);
            workspace[0 + 6] = ponni::TwoHalf::tanh(output_accumulator_6);
            workspace[0 + 7] = ponni::TwoHalf::tanh(output_accumulator_7);
            workspace[0 + 8] = ponni::TwoHalf::tanh(output_accumulator_8);
            workspace[0 + 9] = ponni::TwoHalf::tanh(output_accumulator_9);
          }
          {
            for (int i = 0; i < 6; i++) {
              ponni::TwoHalf sum = ponni::TwoHalf::splat(half_weights(1585 + i));
              for (int j = 0; j < 10; j++) {
                sum = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(1591 + i * 10 + j)), workspace[0 + j], sum);
              }
              workspace[12 + i] = ponni::TwoHalf::tanh(sum);
            }
          }
          {
            ponni::TwoHalf output_accumulator_0 = ponni::TwoHalf::splat(half_weights(2041 + 0));
            ponni::TwoHalf output_accumulator_1 = ponni::TwoHalf::splat(half_weights(2041 + 1));
            ponni::TwoHalf output_accumulator_2 = ponni::TwoHalf::splat(half_weights(2041 + 2));
            ponni::TwoHalf output_accumulator_3 = ponni::TwoHalf::splat(half_weights(2041 + 3));
            ponni::TwoHalf output_accumulator_4 = ponni::TwoHalf::splat(half_weights(2041 + 4));
            ponni::TwoHalf output_accumulator_5 = ponni::TwoHalf::splat(half_weights(2041 + 5));
            for (int ihidden = 0; ihidden < 30; ihidden++) {
              ponni::TwoHalf hidden = ponni::TwoHalf::splat(half_weights(1651 + ihidden));
              for (int iinput = 0; iinput < 12; iinput++) {
                hidden = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(1681 + ihidden * 12 + iinput)), inputs(iinput), hidden);
              }
              hidden = ponni::TwoHalf::tanh(hidden);
              output_accumulator_0 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(2047 + 0 * 30 + ihidden)), hidden, output_accumulator_0);
              output_accumulator_1 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(2047 + 1 * 30 + ihidden)), hidden, output_accumulator_1);
              output_accumulator_2 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(2047 + 2 * 30 + ihidden)), hidden, output_accumulator_2);
              output_accumulator_3 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(2047 + 3 * 30 + ihidden)), hidden, output_accumulator_3);
              output_accumulator_4 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(2047 + 4 * 30 + ihidden)), hidden, output_accumulator_4);
              output_accumulator_5 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(2047 + 5 * 30 + ihidden)), hidden, output_accumulator_5);
            }
            workspace[0 + 0] = ponni::TwoHalf::tanh(output_accumulator_0);
            workspace[0 + 1] = ponni::TwoHalf::tanh(output_accumulator_1);
            workspace[0 + 2] = ponni::TwoHalf::tanh(output_accumulator_2);
            workspace[0 + 3] = ponni::TwoHalf::tanh(output_accumulator_3);
            workspace[0 + 4] = ponni::TwoHalf::tanh(output_accumulator_4);
            workspace[0 + 5] = ponni::TwoHalf::tanh(output_accumulator_5);
          }
          {
            ponni::TwoHalf output_accumulator_0 = ponni::TwoHalf::splat(half_weights(260 + 0));
            ponni::TwoHalf output_accumulator_1 = ponni::TwoHalf::splat(half_weights(260 + 1));
            ponni::TwoHalf output_accumulator_2 = ponni::TwoHalf::splat(half_weights(260 + 2));
            ponni::TwoHalf output_accumulator_3 = ponni::TwoHalf::splat(half_weights(260 + 3));
            ponni::TwoHalf output_accumulator_4 = ponni::TwoHalf::splat(half_weights(260 + 4));
            ponni::TwoHalf output_accumulator_5 = ponni::TwoHalf::splat(half_weights(260 + 5));
            for (int ihidden = 0; ihidden < 30; ihidden++) {
              ponni::TwoHalf hidden = ponni::TwoHalf::splat(half_weights(1651 + ihidden));
              for (int iinput = 0; iinput < 12; iinput++) {
                hidden = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(1681 + ihidden * 12 + iinput)), inputs(iinput), hidden);
              }
              hidden = ponni::TwoHalf::tanh(hidden);
              output_accumulator_0 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(266 + 0 * 30 + ihidden)), hidden, output_accumulator_0);
              output_accumulator_1 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(266 + 1 * 30 + ihidden)), hidden, output_accumulator_1);
              output_accumulator_2 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(266 + 2 * 30 + ihidden)), hidden, output_accumulator_2);
              output_accumulator_3 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(266 + 3 * 30 + ihidden)), hidden, output_accumulator_3);
              output_accumulator_4 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(266 + 4 * 30 + ihidden)), hidden, output_accumulator_4);
              output_accumulator_5 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(266 + 5 * 30 + ihidden)), hidden, output_accumulator_5);
            }
            workspace[6 + 0] = ponni::TwoHalf::tanh(output_accumulator_0);
            workspace[6 + 1] = ponni::TwoHalf::tanh(output_accumulator_1);
            workspace[6 + 2] = ponni::TwoHalf::tanh(output_accumulator_2);
            workspace[6 + 3] = ponni::TwoHalf::tanh(output_accumulator_3);
            workspace[6 + 4] = ponni::TwoHalf::tanh(output_accumulator_4);
            workspace[6 + 5] = ponni::TwoHalf::tanh(output_accumulator_5);
          }
          {
            ponni::TwoHalf output_accumulator_0 = ponni::TwoHalf::splat(half_weights(771 + 0));
            ponni::TwoHalf output_accumulator_1 = ponni::TwoHalf::splat(half_weights(771 + 1));
            ponni::TwoHalf output_accumulator_2 = ponni::TwoHalf::splat(half_weights(771 + 2));
            ponni::TwoHalf output_accumulator_3 = ponni::TwoHalf::splat(half_weights(771 + 3));
            ponni::TwoHalf output_accumulator_4 = ponni::TwoHalf::splat(half_weights(771 + 4));
            ponni::TwoHalf output_accumulator_5 = ponni::TwoHalf::splat(half_weights(771 + 5));
            for (int ihidden = 0; ihidden < 25; ihidden++) {
              ponni::TwoHalf hidden = ponni::TwoHalf::splat(half_weights(446 + ihidden));
              for (int iinput = 0; iinput < 12; iinput++) {
                hidden = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(471 + ihidden * 12 + iinput)), inputs(iinput), hidden);
              }
              hidden = ponni::TwoHalf::tanh(hidden);
              output_accumulator_0 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(777 + 0 * 25 + ihidden)), hidden, output_accumulator_0);
              output_accumulator_1 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(777 + 1 * 25 + ihidden)), hidden, output_accumulator_1);
              output_accumulator_2 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(777 + 2 * 25 + ihidden)), hidden, output_accumulator_2);
              output_accumulator_3 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(777 + 3 * 25 + ihidden)), hidden, output_accumulator_3);
              output_accumulator_4 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(777 + 4 * 25 + ihidden)), hidden, output_accumulator_4);
              output_accumulator_5 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(777 + 5 * 25 + ihidden)), hidden, output_accumulator_5);
            }
            workspace[18 + 0] = ponni::TwoHalf::tanh(output_accumulator_0);
            workspace[18 + 1] = ponni::TwoHalf::tanh(output_accumulator_1);
            workspace[18 + 2] = ponni::TwoHalf::tanh(output_accumulator_2);
            workspace[18 + 3] = ponni::TwoHalf::tanh(output_accumulator_3);
            workspace[18 + 4] = ponni::TwoHalf::tanh(output_accumulator_4);
            workspace[18 + 5] = ponni::TwoHalf::tanh(output_accumulator_5);
          }
          {
            ponni::TwoHalf output_accumulator_0 = ponni::TwoHalf::splat(half_weights(927 + 0));
            ponni::TwoHalf output_accumulator_1 = ponni::TwoHalf::splat(half_weights(927 + 1));
            ponni::TwoHalf output_accumulator_2 = ponni::TwoHalf::splat(half_weights(927 + 2));
            ponni::TwoHalf output_accumulator_3 = ponni::TwoHalf::splat(half_weights(927 + 3));
            ponni::TwoHalf output_accumulator_4 = ponni::TwoHalf::splat(half_weights(927 + 4));
            ponni::TwoHalf output_accumulator_5 = ponni::TwoHalf::splat(half_weights(927 + 5));
            for (int ihidden = 0; ihidden < 25; ihidden++) {
              ponni::TwoHalf hidden = ponni::TwoHalf::splat(half_weights(446 + ihidden));
              for (int iinput = 0; iinput < 12; iinput++) {
                hidden = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(471 + ihidden * 12 + iinput)), inputs(iinput), hidden);
              }
              hidden = ponni::TwoHalf::tanh(hidden);
              output_accumulator_0 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(933 + 0 * 25 + ihidden)), hidden, output_accumulator_0);
              output_accumulator_1 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(933 + 1 * 25 + ihidden)), hidden, output_accumulator_1);
              output_accumulator_2 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(933 + 2 * 25 + ihidden)), hidden, output_accumulator_2);
              output_accumulator_3 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(933 + 3 * 25 + ihidden)), hidden, output_accumulator_3);
              output_accumulator_4 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(933 + 4 * 25 + ihidden)), hidden, output_accumulator_4);
              output_accumulator_5 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(933 + 5 * 25 + ihidden)), hidden, output_accumulator_5);
            }
            workspace[24 + 0] = ponni::TwoHalf::tanh(output_accumulator_0);
            workspace[24 + 1] = ponni::TwoHalf::tanh(output_accumulator_1);
            workspace[24 + 2] = ponni::TwoHalf::tanh(output_accumulator_2);
            workspace[24 + 3] = ponni::TwoHalf::tanh(output_accumulator_3);
            workspace[24 + 4] = ponni::TwoHalf::tanh(output_accumulator_4);
            workspace[24 + 5] = ponni::TwoHalf::tanh(output_accumulator_5);
          }
          {
            ponni::TwoHalf output_accumulator_0 = ponni::TwoHalf::splat(half_weights(1083 + 0));
            ponni::TwoHalf output_accumulator_1 = ponni::TwoHalf::splat(half_weights(1083 + 1));
            ponni::TwoHalf output_accumulator_2 = ponni::TwoHalf::splat(half_weights(1083 + 2));
            ponni::TwoHalf output_accumulator_3 = ponni::TwoHalf::splat(half_weights(1083 + 3));
            ponni::TwoHalf output_accumulator_4 = ponni::TwoHalf::splat(half_weights(1083 + 4));
            ponni::TwoHalf output_accumulator_5 = ponni::TwoHalf::splat(half_weights(1083 + 5));
            for (int ihidden = 0; ihidden < 25; ihidden++) {
              ponni::TwoHalf hidden = ponni::TwoHalf::splat(half_weights(446 + ihidden));
              for (int iinput = 0; iinput < 12; iinput++) {
                hidden = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(471 + ihidden * 12 + iinput)), inputs(iinput), hidden);
              }
              hidden = ponni::TwoHalf::tanh(hidden);
              output_accumulator_0 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(1089 + 0 * 25 + ihidden)), hidden, output_accumulator_0);
              output_accumulator_1 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(1089 + 1 * 25 + ihidden)), hidden, output_accumulator_1);
              output_accumulator_2 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(1089 + 2 * 25 + ihidden)), hidden, output_accumulator_2);
              output_accumulator_3 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(1089 + 3 * 25 + ihidden)), hidden, output_accumulator_3);
              output_accumulator_4 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(1089 + 4 * 25 + ihidden)), hidden, output_accumulator_4);
              output_accumulator_5 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(1089 + 5 * 25 + ihidden)), hidden, output_accumulator_5);
            }
            workspace[30 + 0] = ponni::TwoHalf::tanh(output_accumulator_0);
            workspace[30 + 1] = ponni::TwoHalf::tanh(output_accumulator_1);
            workspace[30 + 2] = ponni::TwoHalf::tanh(output_accumulator_2);
            workspace[30 + 3] = ponni::TwoHalf::tanh(output_accumulator_3);
            workspace[30 + 4] = ponni::TwoHalf::tanh(output_accumulator_4);
            workspace[30 + 5] = ponni::TwoHalf::tanh(output_accumulator_5);
          }
          {
            for (int i = 0; i < 6; i++) {
              ponni::TwoHalf const region_value_0_0 = (workspace[18 + i] + workspace[24 + i]);
              ponni::TwoHalf const region_value_0_1 = (region_value_0_0 + workspace[30 + i]);
              ponni::TwoHalf const region_value_1_0 = (workspace[0 + i] + workspace[6 + i]);
              ponni::TwoHalf const region_value_1_1 = (workspace[12 + i] + region_value_1_0);
              ponni::TwoHalf const region_value_1_2 = (region_value_1_1 + region_value_0_1);
              workspace[18 + i] = region_value_1_2;
            }
          }
          {
            ponni::TwoHalf output_accumulator_0 = ponni::TwoHalf::splat(half_weights(1323 + 0));
            ponni::TwoHalf output_accumulator_1 = ponni::TwoHalf::splat(half_weights(1323 + 1));
            ponni::TwoHalf output_accumulator_2 = ponni::TwoHalf::splat(half_weights(1323 + 2));
            ponni::TwoHalf output_accumulator_3 = ponni::TwoHalf::splat(half_weights(1323 + 3));
            for (int ihidden = 0; ihidden < 12; ihidden++) {
              ponni::TwoHalf hidden = ponni::TwoHalf::splat(half_weights(1239 + ihidden));
              for (int iinput = 0; iinput < 6; iinput++) {
                hidden = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(1251 + ihidden * 6 + iinput)), workspace[18 + iinput], hidden);
              }
              hidden = ponni::TwoHalf::tanh(hidden);
              output_accumulator_0 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(1327 + 0 * 12 + ihidden)), hidden, output_accumulator_0);
              output_accumulator_1 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(1327 + 1 * 12 + ihidden)), hidden, output_accumulator_1);
              output_accumulator_2 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(1327 + 2 * 12 + ihidden)), hidden, output_accumulator_2);
              output_accumulator_3 = ponni::TwoHalf::fma(ponni::TwoHalf::splat(half_weights(1327 + 3 * 12 + ihidden)), hidden, output_accumulator_3);
            }
            outputs(0) = output_accumulator_0;
            outputs(1) = output_accumulator_1;
            outputs(2) = output_accumulator_2;
            outputs(3) = output_accumulator_3;
          }
          for (int i = 0; i < num_outputs; i++) {
            output_view(i,ibatch) = static_cast<Scalar>(outputs(i).low());
            if (has_high_lane) output_view(i,ibatch + 1) = static_cast<Scalar>(outputs(i).high());
          }
        });
  }
};

}  // namespace ponni::generated
