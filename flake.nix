{
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";

    systems.url = "github:nix-systems/default";

    flake-utils = {
      url = "github:numtide/flake-utils";
      inputs.systems.follows = "systems";
    };

    treefmt-nix = {
      url = "github:numtide/treefmt-nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      flake-utils,
      ...
    }@inputs:
    {
      overlays.default = final: prev: {
        bocp = final.callPackage ./bocp.nix {
          nativeArch = true;
          fastMath = true;
          checkMpiHot = false;
        };
      };
    }
    // (flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = import nixpkgs { inherit system; };

        bocp = pkgs.callPackage ./bocp.nix {
          nativeArch = true;
          fastMath = true;
          checkMpiHot = false;
        };
        treefmtEval = (inputs.treefmt-nix.lib.evalModule pkgs ./treefmt.nix).config.build;
      in
      {
        formatter = treefmtEval.wrapper;
        checks = {
          default = bocp;
          formatting = treefmtEval.check self;
        };
        packages = {
          inherit bocp;
          default = bocp;
        };
        devShells.default = pkgs.mkShell {
          inputsFrom = [ bocp ];
          packages = [ pkgs.python3 ];
          NIX_ENFORCE_NO_NATIVE = false;
          preConfigure = ''
            # cc-wrapper can use both the generic and target-qualified variables.
            for variable in $(compgen -v NIX_ENFORCE_NO_NATIVE); do
              unset "$variable"
            done
          '';
          preferLocalBuild = true;
        };
      }
    ));
}
