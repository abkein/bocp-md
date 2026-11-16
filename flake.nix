{
  inputs = {
    system-flake.url = "path:/home/kein/nixos-configuration";
    nixpkgs.follows = "system-flake/nixpkgs";
    flake-utils.follows = "system-flake/flake-utils";
    treefmt-nix.follows = "system-flake/treefmt-nix";
  };

  outputs =
    {
      self,
      nixpkgs,
      flake-utils,
      ...
    }@inputs:
    flake-utils.lib.eachDefaultSystem (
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
        };
      }
    );
}
