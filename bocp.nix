{
  lib,
  stdenv,
  cmake,
  mpi,
  nlohmann_json,
  adios2,
  python3,
  fastMath ? false,
}:

stdenv.mkDerivation {
  pname = "bocp";
  version = "0.2.1";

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
          "include"
          "bocp"
          "tests"
        ]
      )
      || builtins.elem name [ "CMakeLists.txt" ]
      || lib.hasSuffix ".cpp" name
      || lib.hasSuffix ".hpp" name
      || lib.hasSuffix ".py" name;
  };

  nativeBuildInputs = [ cmake ];
  buildInputs = [
    mpi
    nlohmann_json
    adios2
  ];
  nativeCheckInputs = [ python3 ];
  doCheck = true;
  cmakeFlags = [
    "-DBUILD_TESTING=ON"
    (lib.cmakeBool "BOCP_FAST" fastMath)
  ];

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
