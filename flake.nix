{
  inputs = {
    system-flake.url = "path:/home/kein/nixos-configuration";
    nixpkgs.follows = "system-flake/nixpkgs";
    flake-utils.follows = "system-flake/flake-utils";
  };

  outputs =
    { nixpkgs, flake-utils, ... }:
    flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = import nixpkgs { inherit system; };
        bocp = pkgs.callPackage ./bocp.nix { };
      in
      {
        packages = {
          inherit bocp;
          default = bocp;
        };
        checks.default = bocp;
        devShells.default = pkgs.mkShell {
          inputsFrom = [ bocp ];
          packages = [ pkgs.python3 ];
        };
      }
    );
}
