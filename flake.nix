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
      overlays.default = final: _prev: {
        bocp = final.callPackage ./bocp.nix { };
        bocp-pgo = final.bocp.override { enablePgo = true; };
      };
    }
    // (flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = import nixpkgs {
          inherit system;
          overlays = [ self.overlays.default ];
        };
        pgoPackage = pkgs.lib.optionalAttrs pkgs.stdenv.cc.isGNU { inherit (pkgs) bocp-pgo; };
        treefmtEval = (inputs.treefmt-nix.lib.evalModule pkgs ./treefmt.nix).config.build;
      in
      {
        formatter = treefmtEval.wrapper;
        checks = {
          default = pkgs.bocp;
          formatting = treefmtEval.check self;
        }
        // pgoPackage;
        packages = {
          inherit (pkgs) bocp;
          default = pkgs.bocp;
        }
        // pgoPackage;
        devShells.default = pkgs.mkShell {
          inputsFrom = [ pkgs.bocp ];
          packages = [ (pkgs.python3.withPackages (ps: [ ps.h5py ])) ];
        };
      }
    ));
}
