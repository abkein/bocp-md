{
  lib,
  stdenv,
  cmake,
  mpi,
  argparse,
  nlohmann_json,
  adios2,
  python3,
  mpiCheckPhaseHook,
  arch ? null,
  fastMath ? false,
  enablePgo ? false,
  forceTileSize ? 256,
}:

assert lib.assertMsg (
  !enablePgo || (stdenv.cc.isGNU && stdenv.buildPlatform.canExecute stdenv.hostPlatform)
) "BOCP PGO needs GCC and a build machine that can run the training executables";
let
  testPython = python3.withPackages (ps: [
    ps.adios2
    ps.numpy
  ]);
in
stdenv.mkDerivation {
  pname = "bocp";
  version = "0.2.4";

  src = lib.cleanSourceWith {
    src = ./.;
    filter =
      path: type:
      let
        name = baseNameOf path;
      in
      (
        type == "directory"
        && builtins.elem name [
          "src"
          "driver"
          "common"
          "analyzer"
          "cmake"
          "include"
          "bocp"
          "tests"
        ]
      )
      || builtins.elem name [ "CMakeLists.txt" ]
      || lib.hasSuffix ".cmake" name
      || lib.hasSuffix ".cpp" name
      || lib.hasSuffix ".hpp" name
      || lib.hasSuffix ".py" name;
  };

  nativeBuildInputs = [ cmake ] ++ lib.optional enablePgo mpiCheckPhaseHook;
  buildInputs = [
    mpi
    argparse
    nlohmann_json
    adios2
  ];
  passthru.testPython = testPython;
  doCheck = true;
  # BP5 uses MPI shared-memory windows. UCX probes /sys/class/net, which
  # is absent in the Nix sandbox. Leave the installed MPI defaults alone.
  env = {
    OMPI_MCA_osc = "^ucx";
  }
  // lib.optionalAttrs (arch != null) { NIX_CFLAGS_COMPILE = "-march=${arch}"; };
  cmakeFlags = [
    "-DBUILD_TESTING=ON"
    # Keep the Python environment's copy of libadios2 off the C++ search path.
    (lib.cmakeFeature "Python3_EXECUTABLE" (lib.getExe testPython))
    (lib.cmakeBool "BOCP_FAST" fastMath)
    (lib.cmakeFeature "BOCP_FORCE_TILE_SIZE" (toString forceTileSize))
    (lib.cmakeFeature "BOCP_PGO_MODE" (if enablePgo then "generate" else "off"))
  ];
  preBuild = lib.optionalString enablePgo ''
    (
      setupMpiCheck
      export OMPI_MCA_btl=self,sm
      cmake --build . --target train-pgo --parallel "$NIX_BUILD_CORES"
    )
    cmake . -DBOCP_PGO_MODE=use
  '';

  # Local MPI tests need only shared memory, including in the Nix sandbox.
  preCheck = ''
    export OMPI_MCA_btl=self,sm
    export OMPI_MCA_pml=ob1
  '';

  allowSubstitutes = false;

  meta = {
    description = "Direct Coulomb molecular dynamics for a bounded one-component plasma";
    platforms = lib.platforms.linux;
    mainProgram = "bocp";
  };
}
