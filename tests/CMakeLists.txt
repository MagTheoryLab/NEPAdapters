add_executable(nep_adapters_registry_test test_registry.cpp)
target_link_libraries(nep_adapters_registry_test PRIVATE NEPAdapters::nep_adapters)

add_test(NAME nep_adapters_registry_test COMMAND nep_adapters_registry_test)
set_tests_properties(nep_adapters_registry_test PROPERTIES
  LABELS "contract;core")

foreach(backend IN ITEMS cpu cuda)
  if(TARGET NEPAdapters::${backend})
    add_executable(nep_adapters_${backend}_batch_input_validation_test
      test_batch_input_validation.cpp)
    target_link_libraries(nep_adapters_${backend}_batch_input_validation_test
      PRIVATE NEPAdapters::${backend})
    if(backend STREQUAL "cuda")
      target_compile_definitions(nep_adapters_${backend}_batch_input_validation_test
        PRIVATE NEP_ADAPTERS_TEST_CUDA_ENGINE=1)
    endif()
    add_test(NAME nep_adapters_${backend}_batch_input_validation_test
      COMMAND nep_adapters_${backend}_batch_input_validation_test
        "${PROJECT_SOURCE_DIR}/tests/fixtures/spin_density/soc/c3l2s2.nep")
    set_tests_properties(nep_adapters_${backend}_batch_input_validation_test PROPERTIES
      LABELS "contract;validation;${backend};spin" TIMEOUT 30)
  endif()
endforeach()

add_executable(nep_adapters_structure_dispatch_test test_cuda_structure_dispatch.cpp)
target_include_directories(nep_adapters_structure_dispatch_test PRIVATE
  "${PROJECT_SOURCE_DIR}/engines/cuda")
target_link_libraries(nep_adapters_structure_dispatch_test PRIVATE NEPAdapters::nep_adapters)
add_test(NAME nep_adapters_structure_dispatch_test COMMAND nep_adapters_structure_dispatch_test)
set_tests_properties(nep_adapters_structure_dispatch_test PROPERTIES LABELS "contract;cuda_host")

if(TARGET NEPAdapters::cpu)
  # CUDA's file parser/host packing is plain C++ and can be checked without a GPU.
  add_executable(nep_adapters_block_format_test
    test_block_format.cpp
    "${PROJECT_SOURCE_DIR}/engines/cuda/model_protocol.cpp"
    "${PROJECT_SOURCE_DIR}/engines/cuda/model_parameters.cpp")
  target_include_directories(nep_adapters_block_format_test PRIVATE
    "${PROJECT_SOURCE_DIR}/engines/cuda")
  target_link_libraries(nep_adapters_block_format_test PRIVATE NEPAdapters::cpu)
  add_test(NAME nep_adapters_block_format_test COMMAND nep_adapters_block_format_test)
  set_tests_properties(nep_adapters_block_format_test PROPERTIES
    LABELS "contract;parity;cpu;cuda_host;model_format;lammps"
    ENVIRONMENT "OMP_NUM_THREADS=4")


endif()

add_executable(nep_adapters_domain_decomp_contract_test test_domain_decomp_contract.cpp)
target_link_libraries(
  nep_adapters_domain_decomp_contract_test
  PRIVATE
    NEPAdapters::nep_adapters
)

add_test(
  NAME nep_adapters_domain_decomp_contract_test
  COMMAND nep_adapters_domain_decomp_contract_test)
set_tests_properties(nep_adapters_domain_decomp_contract_test PROPERTIES
  LABELS "contract;domain_decomp;lammps")

add_executable(nep_adapters_virial_order_test test_virial_order.cpp)
target_link_libraries(
  nep_adapters_virial_order_test
  PRIVATE
    NEPAdapters::nep_adapters
)

add_test(
  NAME nep_adapters_virial_order_test
  COMMAND nep_adapters_virial_order_test)
set_tests_properties(nep_adapters_virial_order_test PROPERTIES
  LABELS "contract;virial")

add_executable(
  nep_adapters_cuda_radial_basis_bias_test
  test_cuda_radial_basis_bias.cpp)
target_include_directories(
  nep_adapters_cuda_radial_basis_bias_test
  PRIVATE
    "${PROJECT_SOURCE_DIR}/engines/cuda")
target_compile_features(
  nep_adapters_cuda_radial_basis_bias_test
  PRIVATE
    cxx_std_17)
add_test(
  NAME nep_adapters_cuda_radial_basis_bias_test
  COMMAND nep_adapters_cuda_radial_basis_bias_test)
set_tests_properties(
  nep_adapters_cuda_radial_basis_bias_test PROPERTIES
  LABELS "contract;cuda_host;virial;radial_basis")

add_executable(
  nep_adapters_kokkos_view_stride_contract_test
  test_kokkos_view_strides.cpp)
target_include_directories(
  nep_adapters_kokkos_view_stride_contract_test
  PRIVATE
    "${PROJECT_SOURCE_DIR}/frontends/lammps")
target_compile_features(
  nep_adapters_kokkos_view_stride_contract_test
  PRIVATE
    cxx_std_17)
add_test(
  NAME nep_adapters_kokkos_view_stride_contract_test
  COMMAND nep_adapters_kokkos_view_stride_contract_test)
set_tests_properties(
  nep_adapters_kokkos_view_stride_contract_test PROPERTIES
  LABELS "contract;frontend;lammps;kokkos;stride")

set(NEP_ADAPTERS_INSTALL_CONSUMER_TARGETS NEPAdapters::nep_adapters)
foreach(_engine IN ITEMS cpu cuda)
  if(TARGET NEPAdapters::${_engine})
    list(APPEND NEP_ADAPTERS_INSTALL_CONSUMER_TARGETS NEPAdapters::${_engine})
  endif()
endforeach()
string(REPLACE ";" " " NEP_ADAPTERS_INSTALL_CONSUMER_LINK_TARGETS
  "${NEP_ADAPTERS_INSTALL_CONSUMER_TARGETS}")
set(NEP_ADAPTERS_INSTALL_CONSUMER_DEPENDENCY_ARGS)
if(NEP_ADAPTERS_PACKAGE_NEEDS_OPENMP)
  list(APPEND NEP_ADAPTERS_INSTALL_CONSUMER_DEPENDENCY_ARGS
    "-DOpenMP_CXX_FLAGS=${OpenMP_CXX_FLAGS}"
    "-DOpenMP_CXX_LIB_NAMES=${OpenMP_CXX_LIB_NAMES}")
  foreach(_openmp_library IN LISTS OpenMP_CXX_LIB_NAMES)
    list(APPEND NEP_ADAPTERS_INSTALL_CONSUMER_DEPENDENCY_ARGS
      "-DOpenMP_${_openmp_library}_LIBRARY=${OpenMP_${_openmp_library}_LIBRARY}")
  endforeach()
endif()
configure_file(
  test_install_consumer.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/test_install_consumer.cmake"
  @ONLY)
add_test(
  NAME nep_adapters_install_consumer_test
  COMMAND "${CMAKE_COMMAND}" -P
          "${CMAKE_CURRENT_BINARY_DIR}/test_install_consumer.cmake")
set_tests_properties(nep_adapters_install_consumer_test PROPERTIES
  LABELS "install;package;consumer")

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
  add_test(
    NAME nep_adapters_profile_tool_unit_test
    COMMAND "${Python3_EXECUTABLE}" -m unittest -v
            tests.test_run_4090_spin_lmp_profile)
  set_tests_properties(nep_adapters_profile_tool_unit_test PROPERTIES
    LABELS "tooling;python;unit"
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")

  add_test(
    NAME nep_adapters_lammps_baseline_tool_unit_test
    COMMAND "${Python3_EXECUTABLE}" -m unittest -v
            tests.test_run_lammps_baseline_smoke)
  set_tests_properties(nep_adapters_lammps_baseline_tool_unit_test PROPERTIES
    LABELS "tooling;python;unit;lammps"
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")

  add_test(
    NAME nep_adapters_lammps_nep89_tool_unit_test
    COMMAND "${Python3_EXECUTABLE}" -m unittest -v
            tests.test_run_lammps_nep89_smoke)
  set_tests_properties(nep_adapters_lammps_nep89_tool_unit_test PROPERTIES
    LABELS "tooling;python;unit;lammps;nonspin;nep89"
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")

  add_test(
    NAME nep_adapters_lammps_spin_tool_unit_test
    COMMAND "${Python3_EXECUTABLE}" -m unittest -v
            tests.test_run_lammps_spin_smoke)
  set_tests_properties(nep_adapters_lammps_spin_tool_unit_test PROPERTIES
    LABELS "tooling;python;unit;lammps;spin"
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")

  add_test(
    NAME nep_adapters_lammps_source_install_unit_test
    COMMAND "${Python3_EXECUTABLE}" -m unittest -v
            tests.test_install_lammps_source)
  set_tests_properties(nep_adapters_lammps_source_install_unit_test PROPERTIES
    LABELS "tooling;python;unit;lammps;install;source_tree"
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
endif()

if(TARGET NEPAdapters::cpu AND
   EXISTS "${NEP_ADAPTERS_CPU_TEST_DATA_DIR}/nep.txt" AND
   EXISTS "${NEP_ADAPTERS_CPU_TEST_DATA_DIR}/train.xyz" AND
   EXISTS "${NEP_ADAPTERS_CPU_TEST_DATA_DIR}/descriptor.txt")
  add_executable(nep_adapters_cpu_smoke_test test_cpu.cpp)
  target_link_libraries(
    nep_adapters_cpu_smoke_test
    PRIVATE
      NEPAdapters::cpu
  )
  target_compile_definitions(
    nep_adapters_cpu_smoke_test
    PRIVATE
      NEP_ADAPTERS_CPU_TEST_DATA_DIR="${NEP_ADAPTERS_CPU_TEST_DATA_DIR}"
  )
  add_test(NAME nep_adapters_cpu_smoke_test COMMAND nep_adapters_cpu_smoke_test)
  set_tests_properties(nep_adapters_cpu_smoke_test PROPERTIES
    LABELS "smoke;engine;cpu")

  add_executable(
    nep_adapters_cpu_input_validation_test
    test_cpu_input_validation.cpp)
  target_link_libraries(
    nep_adapters_cpu_input_validation_test
    PRIVATE
      NEPAdapters::cpu)
  target_include_directories(
    nep_adapters_cpu_input_validation_test
    PRIVATE
      "${PROJECT_SOURCE_DIR}/engines/cpu")
  target_compile_definitions(
    nep_adapters_cpu_input_validation_test
    PRIVATE
      NEP_ADAPTERS_CPU_TEST_DATA_DIR="${NEP_ADAPTERS_CPU_TEST_DATA_DIR}")
  add_test(
    NAME nep_adapters_cpu_input_validation_test
    COMMAND nep_adapters_cpu_input_validation_test)
  set_tests_properties(
    nep_adapters_cpu_input_validation_test PROPERTIES
    LABELS "contract;engine;cpu;validation")

  add_executable(nep_adapters_cpu_lammps_neighbors_test
    test_cpu_lammps_neighbors.cpp)
  target_link_libraries(
    nep_adapters_cpu_lammps_neighbors_test
    PRIVATE
      NEPAdapters::cpu
  )
  if(NEP_ADAPTERS_CPU_ENABLE_OPENMP)
    if(DEFINED NEP_ADAPTERS_CPU_OPENMP_ROOT AND NOT DEFINED OpenMP_ROOT)
      set(OpenMP_ROOT "${NEP_ADAPTERS_CPU_OPENMP_ROOT}")
    endif()
    find_package(OpenMP REQUIRED COMPONENTS CXX)
    target_link_libraries(
      nep_adapters_cpu_lammps_neighbors_test
      PRIVATE
        OpenMP::OpenMP_CXX
    )
    target_compile_definitions(
      nep_adapters_cpu_lammps_neighbors_test
      PRIVATE
        NEP_ADAPTERS_TEST_EXPECT_OPENMP=1
    )
  endif()
  target_compile_definitions(
    nep_adapters_cpu_lammps_neighbors_test
    PRIVATE
      NEP_ADAPTERS_PARITY_MODEL_PATH="${NEP_ADAPTERS_CPU_TEST_DATA_DIR}/nep.txt"
      NEP_ADAPTERS_PARITY_XYZ_PATH="${NEP_ADAPTERS_CPU_TEST_DATA_DIR}/train.xyz"
  )
  add_test(
    NAME nep_adapters_cpu_lammps_neighbors_test
    COMMAND nep_adapters_cpu_lammps_neighbors_test)
  set_tests_properties(nep_adapters_cpu_lammps_neighbors_test PROPERTIES
    LABELS "baseline;engine;cpu;lammps")
endif()

if(TARGET NEPAdapters::cpu AND
   EXISTS "${NEP_ADAPTERS_QNEP_TEST_DATA_DIR}/nep.txt" AND
   EXISTS "${NEP_ADAPTERS_QNEP_TEST_DATA_DIR}/xyz.in")
  add_executable(nep_adapters_cpu_qnep_test test_cpu_qnep.cpp)
  target_link_libraries(
    nep_adapters_cpu_qnep_test
    PRIVATE
      NEPAdapters::cpu
  )
  target_compile_definitions(
    nep_adapters_cpu_qnep_test
    PRIVATE
      NEP_ADAPTERS_QNEP_TEST_DATA_DIR="${NEP_ADAPTERS_QNEP_TEST_DATA_DIR}"
  )
  add_test(NAME nep_adapters_cpu_qnep_test COMMAND nep_adapters_cpu_qnep_test)
  set_tests_properties(nep_adapters_cpu_qnep_test PROPERTIES
    LABELS "smoke;engine;cpu;qnep")
endif()

if(TARGET NEPAdapters::cpu)
  add_executable(nep_adapters_cpu_production_api_test
    test_cpu_production_api.cpp)
  target_link_libraries(
    nep_adapters_cpu_production_api_test
    PRIVATE
      NEPAdapters::cpu)
  target_compile_definitions(
    nep_adapters_cpu_production_api_test
    PRIVATE
      NEP_ADAPTERS_PRODUCTION_FIXTURE_DIR="${PROJECT_SOURCE_DIR}/tests/fixtures/production_api")
  add_test(
    NAME nep_adapters_cpu_production_api_test
    COMMAND nep_adapters_cpu_production_api_test)
  set_tests_properties(
    nep_adapters_cpu_production_api_test
    PROPERTIES LABELS "production;contract;oracle;engine;cpu;dftd3;dipole;polarizability;cancellation")

  set(_nep_cpu_reference_target_added OFF)
  foreach(_reference_dir IN ITEMS
      "${NEP_ADAPTERS_NEP_CPU_NEP_TEST_DATA_DIR}"
      "${NEP_ADAPTERS_QNEP_TEST_DATA_DIR}")
    if(EXISTS "${_reference_dir}/nep.txt" AND
       EXISTS "${_reference_dir}/xyz.in" AND
       EXISTS "${_reference_dir}/force_analytical_ref.out" AND
       EXISTS "${_reference_dir}/virial_ref.out" AND
       EXISTS "${_reference_dir}/descriptor_ref.out")
      set(_nep_cpu_reference_target_added ON)
    endif()
  endforeach()

  if(_nep_cpu_reference_target_added)
    add_executable(nep_adapters_cpu_nep_cpu_reference_test
      test_nep_cpu_reference.cpp)
    target_link_libraries(
      nep_adapters_cpu_nep_cpu_reference_test
      PRIVATE
        NEPAdapters::cpu)
  endif()

  if(TARGET nep_adapters_cpu_nep_cpu_reference_test AND
     EXISTS "${NEP_ADAPTERS_NEP_CPU_NEP_TEST_DATA_DIR}/descriptor_ref.out")
    add_test(
      NAME nep_adapters_cpu_nep3_unsupported_test
      COMMAND nep_adapters_cpu_nep_cpu_reference_test
              "${NEP_ADAPTERS_NEP_CPU_NEP_TEST_DATA_DIR}"
              --expect-unsupported)
    set_tests_properties(
      nep_adapters_cpu_nep3_unsupported_test
      PROPERTIES LABELS "contract;engine;cpu;nep3;unsupported")
  endif()

  if(TARGET nep_adapters_cpu_nep_cpu_reference_test AND
     EXISTS "${NEP_ADAPTERS_QNEP_TEST_DATA_DIR}/descriptor_ref.out")
    add_test(
      NAME nep_adapters_cpu_nep_cpu_qnep_reference_test
      COMMAND nep_adapters_cpu_nep_cpu_reference_test
              "${NEP_ADAPTERS_QNEP_TEST_DATA_DIR}")
    set_tests_properties(
      nep_adapters_cpu_nep_cpu_qnep_reference_test
      PROPERTIES LABELS "parity;oracle;engine;cpu;nep_cpu;qnep")
  endif()
endif()

if(TARGET NEPAdapters::cuda AND
   EXISTS "${NEP_ADAPTERS_NEP_CPU_NEP_TEST_DATA_DIR}/descriptor_ref.out" AND
   EXISTS "${NEP_ADAPTERS_QNEP_TEST_DATA_DIR}/descriptor_ref.out")
  add_executable(nep_adapters_cuda_nep_cpu_reference_test
    test_nep_cpu_reference.cpp)
  target_link_libraries(
    nep_adapters_cuda_nep_cpu_reference_test
    PRIVATE
      NEPAdapters::cuda)
  target_compile_definitions(
    nep_adapters_cuda_nep_cpu_reference_test
    PRIVATE
      NEP_ADAPTERS_REFERENCE_CUDA=1)

  add_test(
    NAME nep_adapters_cuda_nep_cpu_nep3_unsupported_test
    COMMAND nep_adapters_cuda_nep_cpu_reference_test
            "${NEP_ADAPTERS_NEP_CPU_NEP_TEST_DATA_DIR}"
            --expect-unsupported)
  set_tests_properties(
    nep_adapters_cuda_nep_cpu_nep3_unsupported_test
    PROPERTIES LABELS "contract;engine;cuda;device;nep_cpu;nep3;unsupported")

  add_test(
    NAME nep_adapters_cuda_nep_cpu_qnep_reference_test
    COMMAND nep_adapters_cuda_nep_cpu_reference_test
            "${NEP_ADAPTERS_QNEP_TEST_DATA_DIR}")
  set_tests_properties(
    nep_adapters_cuda_nep_cpu_qnep_reference_test
    PROPERTIES LABELS "parity;oracle;engine;cuda;device;nep_cpu;qnep")
endif()

if(TARGET NEPAdapters::cuda AND
   EXISTS "${NEP_ADAPTERS_CPU_TEST_DATA_DIR}/nep.txt")
  add_executable(nep_adapters_cuda_contract_test test_cuda_engine_contract.cpp)
  target_link_libraries(
    nep_adapters_cuda_contract_test
    PRIVATE
      NEPAdapters::cuda
  )
  target_include_directories(
    nep_adapters_cuda_contract_test
    PRIVATE
      "${PROJECT_SOURCE_DIR}/engines/cuda"
  )
  target_compile_definitions(
    nep_adapters_cuda_contract_test
    PRIVATE
      NEP_ADAPTERS_CUDA_TEST_MODEL_PATH="${NEP_ADAPTERS_CPU_TEST_DATA_DIR}/nep.txt"
  )
  add_test(NAME nep_adapters_cuda_contract_test COMMAND nep_adapters_cuda_contract_test)
  set_tests_properties(nep_adapters_cuda_contract_test PROPERTIES
    LABELS "contract;engine;cuda")

  if(TARGET NEPAdapters::cpu)
    add_executable(nep_adapters_cuda_internal_neighbor_growth_test
      test_cuda_internal_neighbor_growth.cpp)
    target_link_libraries(nep_adapters_cuda_internal_neighbor_growth_test
      PRIVATE NEPAdapters::cuda NEPAdapters::cpu)
    add_test(NAME nep_adapters_cuda_internal_neighbor_growth_test
      COMMAND nep_adapters_cuda_internal_neighbor_growth_test)
    set_tests_properties(nep_adapters_cuda_internal_neighbor_growth_test PROPERTIES
      LABELS "regression;engine;cuda;batch;parity"
      ENVIRONMENT "OMP_NUM_THREADS=1")
  endif()

  add_executable(nep_adapters_cuda_batch_interface_test test_cuda_batch_interface.cpp)
  target_link_libraries(
    nep_adapters_cuda_batch_interface_test
    PRIVATE
      NEPAdapters::cuda
  )
  target_compile_definitions(
    nep_adapters_cuda_batch_interface_test
    PRIVATE
      NEP_ADAPTERS_CUDA_TEST_MODEL_PATH="${NEP_ADAPTERS_CPU_TEST_DATA_DIR}/nep.txt"
  )
  add_test(
    NAME nep_adapters_cuda_batch_interface_test
    COMMAND nep_adapters_cuda_batch_interface_test)
  set_tests_properties(nep_adapters_cuda_batch_interface_test PROPERTIES
    LABELS "contract;engine;cuda;batch")

  add_executable(nep_adapters_cuda_lammps_host_sim_test test_cuda_lammps_host_sim.cpp)
  target_link_libraries(
    nep_adapters_cuda_lammps_host_sim_test
    PRIVATE
      NEPAdapters::cuda
  )
  target_compile_definitions(
    nep_adapters_cuda_lammps_host_sim_test
    PRIVATE
      NEP_ADAPTERS_CUDA_TEST_MODEL_PATH="${NEP_ADAPTERS_CPU_TEST_DATA_DIR}/nep.txt"
  )
  add_test(
    NAME nep_adapters_cuda_lammps_host_sim_test
    COMMAND nep_adapters_cuda_lammps_host_sim_test)
  set_tests_properties(nep_adapters_cuda_lammps_host_sim_test PROPERTIES
    LABELS "contract;engine;cuda;lammps")

  if(EXISTS "${NEP_ADAPTERS_QNEP_TEST_DATA_DIR}/nep.txt" AND
     EXISTS "${NEP_ADAPTERS_QNEP_TEST_DATA_DIR}/xyz.in" AND
     EXISTS "${NEP_ADAPTERS_QNEP_TEST_DATA_DIR}/force_analytical_ref.out" AND
     EXISTS "${NEP_ADAPTERS_QNEP_TEST_DATA_DIR}/virial_ref.out")
    add_executable(nep_adapters_cuda_qnep_reference_test
      test_cuda_qnep_reference.cpp)
    target_link_libraries(
      nep_adapters_cuda_qnep_reference_test
      PRIVATE
        NEPAdapters::cuda
        NEPAdapters::cpu
    )
    target_compile_definitions(
      nep_adapters_cuda_qnep_reference_test
      PRIVATE
        NEP_ADAPTERS_QNEP_TEST_DATA_DIR="${NEP_ADAPTERS_QNEP_TEST_DATA_DIR}"
    )
    add_test(
      NAME nep_adapters_cuda_qnep_reference_test
      COMMAND nep_adapters_cuda_qnep_reference_test)
    set_tests_properties(nep_adapters_cuda_qnep_reference_test PROPERTIES
      LABELS "parity;engine;cuda;device;qnep")
    if(NEP_ADAPTERS_CUDA_ENABLE_QNEP_PPPM)
      add_test(
        NAME nep_adapters_cuda_qnep_pppm_reference_test
        COMMAND nep_adapters_cuda_qnep_reference_test)
      set_tests_properties(nep_adapters_cuda_qnep_pppm_reference_test PROPERTIES
        LABELS "parity;engine;cuda;device;qnep;pppm"
        ENVIRONMENT "NEP_ADAPTERS_QNEP_KSPACE=pppm")
    else()
      add_test(
        NAME nep_adapters_cuda_qnep_pppm_disabled_test
        COMMAND nep_adapters_cuda_qnep_reference_test)
      set_tests_properties(nep_adapters_cuda_qnep_pppm_disabled_test PROPERTIES
        LABELS "contract;engine;cuda;device;qnep;pppm"
        ENVIRONMENT
          "NEP_ADAPTERS_QNEP_KSPACE=pppm;NEP_ADAPTERS_TEST_EXPECT_PPPM_DISABLED=1")
    endif()
  endif()

  add_executable(nep_adapters_cuda_lammps_kk_sim_test test_cuda_lammps_kk_sim.cu)
  target_link_libraries(
    nep_adapters_cuda_lammps_kk_sim_test
    PRIVATE
      NEPAdapters::cuda
  )
  target_include_directories(
    nep_adapters_cuda_lammps_kk_sim_test
    PRIVATE
      "${PROJECT_SOURCE_DIR}/engines/cuda"
  )
  set_target_properties(nep_adapters_cuda_lammps_kk_sim_test PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON)
  add_test(
    NAME nep_adapters_cuda_lammps_kk_sim_test
    COMMAND nep_adapters_cuda_lammps_kk_sim_test)
  set_tests_properties(nep_adapters_cuda_lammps_kk_sim_test PROPERTIES
    LABELS "contract;engine;cuda;device;lammps;kokkos")

  add_executable(
    nep_adapters_cuda_lammps_reuse_overflow_test
    test_cuda_lammps_reuse_overflow.cu)
  target_link_libraries(
    nep_adapters_cuda_lammps_reuse_overflow_test
    PRIVATE
      NEPAdapters::cuda)
  set_target_properties(
    nep_adapters_cuda_lammps_reuse_overflow_test PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON)
  add_test(
    NAME nep_adapters_cuda_lammps_reuse_overflow_test
    COMMAND nep_adapters_cuda_lammps_reuse_overflow_test)
  set_tests_properties(
    nep_adapters_cuda_lammps_reuse_overflow_test PROPERTIES
    LABELS "contract;engine;cuda;device;lammps;neighbors;reuse")


  add_executable(nep_adapters_cuda_device_model_test test_cuda_device_model.cu)
  target_link_libraries(
    nep_adapters_cuda_device_model_test
    PRIVATE
      NEPAdapters::cuda
  )
  target_include_directories(
    nep_adapters_cuda_device_model_test
    PRIVATE
      "${PROJECT_SOURCE_DIR}/engines/cuda"
  )
  set_target_properties(nep_adapters_cuda_device_model_test PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON)
  add_test(
    NAME nep_adapters_cuda_device_model_test
    COMMAND nep_adapters_cuda_device_model_test)
  set_tests_properties(nep_adapters_cuda_device_model_test PROPERTIES
    LABELS "contract;engine;cuda;device")

  add_executable(nep_adapters_cuda_radial_batch_force_test
    test_cuda_radial_batch_force.cpp)
  target_link_libraries(
    nep_adapters_cuda_radial_batch_force_test
    PRIVATE
      NEPAdapters::cuda
  )
  add_test(
    NAME nep_adapters_cuda_radial_batch_force_test
    COMMAND nep_adapters_cuda_radial_batch_force_test)
  set_tests_properties(nep_adapters_cuda_radial_batch_force_test PROPERTIES
    LABELS "parity;engine;cuda;device;force")

  add_executable(nep_adapters_cuda_nep5_batch_force_test
    test_cuda_nep5_batch_force.cpp)
  target_link_libraries(
    nep_adapters_cuda_nep5_batch_force_test
    PRIVATE
      NEPAdapters::cuda
  )
  add_test(
    NAME nep_adapters_cuda_nep5_batch_force_test
    COMMAND nep_adapters_cuda_nep5_batch_force_test)
  set_tests_properties(nep_adapters_cuda_nep5_batch_force_test PROPERTIES
    LABELS "parity;engine;cuda;device;force")

  add_executable(nep_adapters_cuda_zbl_batch_force_test
    test_cuda_zbl_batch_force.cpp)
  target_link_libraries(
    nep_adapters_cuda_zbl_batch_force_test
    PRIVATE
      NEPAdapters::cuda
  )
  add_test(
    NAME nep_adapters_cuda_zbl_batch_force_test
    COMMAND nep_adapters_cuda_zbl_batch_force_test)
  set_tests_properties(nep_adapters_cuda_zbl_batch_force_test PROPERTIES
    LABELS "parity;engine;cuda;device;force")

  add_executable(nep_adapters_cuda_angular_batch_force_test
    test_cuda_angular_batch_force.cpp)
  target_link_libraries(
    nep_adapters_cuda_angular_batch_force_test
    PRIVATE
      NEPAdapters::cuda
  )
  add_test(
    NAME nep_adapters_cuda_angular_batch_force_test
    COMMAND nep_adapters_cuda_angular_batch_force_test)
  set_tests_properties(nep_adapters_cuda_angular_batch_force_test PROPERTIES
    LABELS "parity;engine;cuda;device;force")

  add_executable(nep_adapters_cuda_q222_batch_force_test
    test_cuda_q222_batch_force.cpp)
  target_link_libraries(
    nep_adapters_cuda_q222_batch_force_test
    PRIVATE
      NEPAdapters::cuda
  )
  add_test(
    NAME nep_adapters_cuda_q222_batch_force_test
    COMMAND nep_adapters_cuda_q222_batch_force_test)
  set_tests_properties(nep_adapters_cuda_q222_batch_force_test PROPERTIES
    LABELS "parity;engine;cuda;device;force")

  add_executable(nep_adapters_cuda_q1111_batch_force_test
    test_cuda_q1111_batch_force.cpp)
  target_link_libraries(
    nep_adapters_cuda_q1111_batch_force_test
    PRIVATE
      NEPAdapters::cuda
  )
  add_test(
    NAME nep_adapters_cuda_q1111_batch_force_test
    COMMAND nep_adapters_cuda_q1111_batch_force_test)
  set_tests_properties(nep_adapters_cuda_q1111_batch_force_test PROPERTIES
    LABELS "parity;engine;cuda;device;force")

  add_executable(nep_adapters_cuda_q112_batch_force_test
    test_cuda_q112_batch_force.cpp)
  target_link_libraries(
    nep_adapters_cuda_q112_batch_force_test
    PRIVATE
      NEPAdapters::cuda
  )
  add_test(
    NAME nep_adapters_cuda_q112_batch_force_test
    COMMAND nep_adapters_cuda_q112_batch_force_test)
  set_tests_properties(nep_adapters_cuda_q112_batch_force_test PROPERTIES
    LABELS "parity;engine;cuda;device;force")

  add_executable(nep_adapters_cuda_q123_batch_force_test
    test_cuda_q123_batch_force.cpp)
  target_link_libraries(
    nep_adapters_cuda_q123_batch_force_test
    PRIVATE
      NEPAdapters::cuda
  )
  add_test(
    NAME nep_adapters_cuda_q123_batch_force_test
    COMMAND nep_adapters_cuda_q123_batch_force_test)
  set_tests_properties(nep_adapters_cuda_q123_batch_force_test PROPERTIES
    LABELS "parity;engine;cuda;device;force")

  add_executable(nep_adapters_cuda_q233_batch_force_test
    test_cuda_q233_batch_force.cpp)
  target_link_libraries(
    nep_adapters_cuda_q233_batch_force_test
    PRIVATE
      NEPAdapters::cuda
  )
  add_test(
    NAME nep_adapters_cuda_q233_batch_force_test
    COMMAND nep_adapters_cuda_q233_batch_force_test)
  set_tests_properties(nep_adapters_cuda_q233_batch_force_test PROPERTIES
    LABELS "parity;engine;cuda;device;force")

  add_executable(nep_adapters_cuda_q134_batch_force_test
    test_cuda_q134_batch_force.cpp)
  target_link_libraries(
    nep_adapters_cuda_q134_batch_force_test
    PRIVATE
      NEPAdapters::cuda
  )
  add_test(
    NAME nep_adapters_cuda_q134_batch_force_test
    COMMAND nep_adapters_cuda_q134_batch_force_test)
  set_tests_properties(nep_adapters_cuda_q134_batch_force_test PROPERTIES
    LABELS "parity;engine;cuda;device;force")
endif()

if(TARGET NEPAdapters::cuda AND TARGET NEPAdapters::cpu)
  add_executable(
    nep_adapters_cuda_protocol_extensions_test
    test_cuda_protocol_extensions.cpp)
  target_link_libraries(
    nep_adapters_cuda_protocol_extensions_test
    PRIVATE
      NEPAdapters::cuda
      NEPAdapters::cpu)
  add_test(
    NAME nep_adapters_cuda_protocol_extensions_test
    COMMAND nep_adapters_cuda_protocol_extensions_test)
  set_tests_properties(
    nep_adapters_cuda_protocol_extensions_test
    PROPERTIES LABELS "parity;protocol;engine;cpu;cuda;device")
endif()

if(TARGET NEPAdapters::cuda AND
   TARGET NEPAdapters::cpu)
  add_executable(nep_adapters_cuda_cpu_triclinic_parity_test
    test_cuda_cpu_triclinic_parity.cpp)
  target_link_libraries(
    nep_adapters_cuda_cpu_triclinic_parity_test
    PRIVATE
      NEPAdapters::cuda
      NEPAdapters::cpu
  )
  add_test(
    NAME nep_adapters_cuda_cpu_triclinic_parity_test
    COMMAND nep_adapters_cuda_cpu_triclinic_parity_test)
  set_tests_properties(nep_adapters_cuda_cpu_triclinic_parity_test PROPERTIES
    LABELS "parity;engine;cuda;device;cpu;triclinic;batch;multi_structure")
endif()

if(TARGET NEPAdapters::cpu)
  add_executable(nep_adapters_fp64_oracle_test
    test_fp64_oracle.cpp
    "${NEP_ADAPTERS_CPU_SOURCE_DIR}/nep.cpp"
    "${NEP_ADAPTERS_CPU_SOURCE_DIR}/neighbor_nep.cpp"
    "${NEP_ADAPTERS_CPU_SOURCE_DIR}/ewald_nep.cpp"
  )
  target_link_libraries(
    nep_adapters_fp64_oracle_test
    PRIVATE
      NEPAdapters::cpu
  )
  target_include_directories(
    nep_adapters_fp64_oracle_test
    PRIVATE
      "${PROJECT_SOURCE_DIR}/engines/cpu_common"
      "${NEP_ADAPTERS_CPU_SOURCE_DIR}"
      "${PROJECT_SOURCE_DIR}/tests"
  )
  target_compile_definitions(
    nep_adapters_fp64_oracle_test
    PRIVATE
      NEP=NEPAdaptersFp64OracleNativeNEP
      EwaldNep=NEPAdaptersFp64OracleNativeEwaldNep
      find_neighbor_list_small_box=nep_adapters_fp64_oracle_find_neighbor_list_small_box
      NEP_ADAPTERS_FP64_MODEL_PATH="${NEP_ADAPTERS_CPU_TEST_DATA_DIR}/nep.txt"
      NEP_ADAPTERS_FP64_XYZ_PATH="${NEP_ADAPTERS_CPU_TEST_DATA_DIR}/train.xyz"
      NEP_ADAPTERS_FP64_DESCRIPTOR_PATH="${NEP_ADAPTERS_CPU_TEST_DATA_DIR}/descriptor.txt"
      NEP_ADAPTERS_FP64_QNEP_MODEL_PATH="${NEP_ADAPTERS_QNEP_TEST_DATA_DIR}/nep.txt"
      NEP_ADAPTERS_FP64_QNEP_XYZ_PATH="${NEP_ADAPTERS_QNEP_TEST_DATA_DIR}/xyz.in"
      NEP_ADAPTERS_FP64_QNEP_FORCE_PATH="${NEP_ADAPTERS_QNEP_TEST_DATA_DIR}/force_analytical_ref.out"
      NEP_ADAPTERS_FP64_QNEP_VIRIAL_PATH="${NEP_ADAPTERS_QNEP_TEST_DATA_DIR}/virial_ref.out"
      NEP_ADAPTERS_FP64_QNEP_DESCRIPTOR_PATH="${NEP_ADAPTERS_QNEP_TEST_DATA_DIR}/descriptor_ref.out"
      NEP_ADAPTERS_FP64_SPIN_MODEL_PATH="${PROJECT_SOURCE_DIR}/tests/fixtures/spin_density/soc/c3l2s2.nep"
      NEP_ADAPTERS_FP64_SPIN_REFERENCE_PATH="${PROJECT_SOURCE_DIR}/tests/fixtures/spin_density/lammps/reference_small_pbc.txt"
  )
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(
      nep_adapters_fp64_oracle_test
      PRIVATE
        -fno-fast-math
        -ffp-contract=off
    )
  elseif(MSVC)
    target_compile_options(nep_adapters_fp64_oracle_test PRIVATE /fp:strict)
  endif()
  set(NEP_ADAPTERS_FP64_ORACLE_CUDA_LABEL "")
  if(TARGET NEPAdapters::cuda)
    find_package(CUDAToolkit REQUIRED)
    target_include_directories(
      nep_adapters_fp64_oracle_test
      PRIVATE
        ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
    )
    target_link_libraries(
      nep_adapters_fp64_oracle_test
      PRIVATE
        NEPAdapters::cuda
        CUDA::cudart
    )
    target_compile_definitions(
      nep_adapters_fp64_oracle_test
      PRIVATE
        NEP_ADAPTERS_FP64_COMPARE_CUDA=1
    )
    set(NEP_ADAPTERS_FP64_ORACLE_CUDA_LABEL ";cuda")
  endif()
  add_test(
    NAME nep_adapters_fp64_oracle_test
    COMMAND nep_adapters_fp64_oracle_test)
  set_tests_properties(nep_adapters_fp64_oracle_test PROPERTIES
    LABELS "parity;oracle;fp64;cpu;qnep;spin${NEP_ADAPTERS_FP64_ORACLE_CUDA_LABEL}")


endif()

if(TARGET NEPAdapters::cpu AND
   EXISTS "${NEP_ADAPTERS_NEP89_MODEL_PATH}" AND
   EXISTS "${NEP_ADAPTERS_NEP89_XYZ_PATH}")
  add_executable(nep_adapters_cpu_nep89_smoke_test test_cpu_nep89.cpp)
  target_link_libraries(
    nep_adapters_cpu_nep89_smoke_test
    PRIVATE
      NEPAdapters::cpu
  )
  target_compile_definitions(
    nep_adapters_cpu_nep89_smoke_test
    PRIVATE
      NEP_ADAPTERS_NEP89_MODEL_PATH="${NEP_ADAPTERS_NEP89_MODEL_PATH}"
      NEP_ADAPTERS_NEP89_XYZ_PATH="${NEP_ADAPTERS_NEP89_XYZ_PATH}"
  )
  add_test(NAME nep_adapters_cpu_nep89_smoke_test COMMAND nep_adapters_cpu_nep89_smoke_test)
  set_tests_properties(nep_adapters_cpu_nep89_smoke_test PROPERTIES
    LABELS "smoke;engine;cpu;large_model;nep89")
endif()

# Frozen oracles originate from independent e3nn/autograd (SOC) and Legendre/FD (non-SOC) implementations.
foreach(backend cpu cuda)
  if(TARGET NEPAdapters::${backend})
    add_executable(nep_adapters_${backend}_spin_density_test test_spin_density_oracle.cpp)
    target_link_libraries(nep_adapters_${backend}_spin_density_test PRIVATE NEPAdapters::${backend})
    if(backend STREQUAL "cpu")
      target_compile_definitions(nep_adapters_${backend}_spin_density_test PRIVATE NEP_ADAPTERS_TEST_CPU_ENGINE=1)
    else()
      target_link_libraries(nep_adapters_${backend}_spin_density_test PRIVATE CUDA::cudart)
    endif()
    add_test(NAME nep_adapters_${backend}_spin_wall_test
      COMMAND nep_adapters_${backend}_spin_density_test
        "${PROJECT_SOURCE_DIR}/tests/fixtures/spin_density/soc/c3l2s2.nep"
        "${CMAKE_CURRENT_BINARY_DIR}/spin_wall_${backend}_variant.nep" --spin-wall)
    set_tests_properties(nep_adapters_${backend}_spin_wall_test PROPERTIES
      LABELS "contract;oracle;${backend};spin;lammps" ENVIRONMENT "OMP_NUM_THREADS=4")
    file(GLOB density_oracles "${PROJECT_SOURCE_DIR}/tests/fixtures/spin_density/*/*.dat")
    foreach(oracle ${density_oracles})
      get_filename_component(shape "${oracle}" NAME_WE)
      get_filename_component(family "${oracle}" DIRECTORY)
      get_filename_component(family "${family}" NAME)
      string(REGEX REPLACE "\\.dat$" ".nep" model "${oracle}")
      set(name nep_adapters_${backend}_spin_density_${family}_${shape}_test)
      add_test(NAME ${name} COMMAND nep_adapters_${backend}_spin_density_test "${model}" "${oracle}")
      set_tests_properties(${name} PROPERTIES LABELS "oracle;parity;${backend};spin;density;lammps" ENVIRONMENT "OMP_NUM_THREADS=4")
    endforeach()
  endif()
endforeach()
