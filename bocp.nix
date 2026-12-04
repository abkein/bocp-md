{
  lib,
  stdenv,
  cmake,
  mpi,
  nlohmann_json,
  adios2,
  python3,
  nativeArch ? false,
  fastMath ? false,
  checkMpiHot ? true,
}:

stdenv.mkDerivation {
  pname = "bocp";
  version = "0.2.0";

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
    (lib.cmakeBool "BOCP_NATIVE_ARCH" nativeArch)
    (lib.cmakeBool "BOCP_FAST" fastMath)
    (lib.cmakeBool "BOCP_CHECK_MPI_HOT" checkMpiHot)
  ];
  # stdenv also initializes this from the derivation when starting build shells.
  # An explicit false prevents it from restoring the default value of 1.
  NIX_ENFORCE_NO_NATIVE = !nativeArch;
  preConfigure = lib.optionalString nativeArch ''
    # cc-wrapper can use both the generic and target-qualified variables.
    for variable in $(compgen -v NIX_ENFORCE_NO_NATIVE); do
      unset "$variable"
    done
  '';
  preferLocalBuild = nativeArch;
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
