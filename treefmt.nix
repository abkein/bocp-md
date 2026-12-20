{ config, pkgs, ... }:
let
  llvm = pkgs.llvmPackages_22;
  clang-tools = llvm.clang-tools;
  rumdl = pkgs.symlinkJoin {
    name = "rumdl-wrapped";
    paths = [ pkgs.rumdl ];
    buildInputs = [ pkgs.makeWrapper ];
    postBuild = ''
      wrapProgram $out/bin/rumdl \
        --prefix PATH : ${
          pkgs.lib.makeBinPath (
            [ clang-tools ]
            ++ (with pkgs; [
              shellcheck
              shfmt
              yamllint
              nixfmt
              tombi
              ruff
              jq
            ])
          )
        }
    '';
    allowSubstitutes = false;
    meta.mainProgram = "rumdl";
  };
in
{
  projectRootFile = "flake.nix";

  settings = {
    walk = "git"; # 'auto', 'git', 'jujutsu' or 'filesystem'
    verbose = 1;
    enableDefaultExcludes = true;
    excludes = [
      "*.diff"
      "*.aml"
      "**/shadow/*"
    ];
  };

  programs = {
    nixfmt = {
      enable = true;
      strict = true;
      indent = 2;
    };

    jq = {
      enable = true;
      indentWidth = 2;
    };

    clang-format = {
      enable = true;
      package = clang-tools;
    };

    clang-tidy = {
      enable = true;
      package = clang-tools;
      configFile = ./.clang-tidy;
      quiet = false;
      # A string keeps the local build directory out of the Nix inputs.
      compileCommandsPath = "build";
      # Apply tidy fixes before clang-format formats the resulting code.
      priority = -1;
    };

    dos2unix.enable = true;

    rumdl-format = {
      enable = true;
      package = rumdl;
      includes = [
        "*.md"
        "*.mdx"
      ];
      priority = -1;
    };

    rumdl-check = {
      enable = true;
      package = rumdl;
      includes = [
        "*.md"
        "*.mdx"
      ];
    };

    yamllint = {
      enable = true;
      includes = [
        "*.yaml"
        "*.yml"
        ".clang-format"
        ".clang-tidy"
      ];
      excludes = [ "resources/themes/*" ];
    };

    nixf-diagnose = {
      enable = true;
      variableLookup = true;
      # Ensure nixfmt cleans up after nixf-diagnose.
      priority = -1;
    };

    shellcheck = {
      enable = true;
      external-sources = true;
      extra-checks = [ "all" ];
    };

    latexindent.enable = true;

    ruff-format = {
      enable = true;
      lineLength = 120;
      priority = -1;
    };

    ruff-check.enable = true;
  };

  settings.formatter = {
    nixfmt.options = [ "--verify" ];

    clang-tidy.options = [ "--warnings-as-errors=*" ];

    yamllint.options = [ "--strict" ];

    rumdl-format.options = [
      "--quiet"
      "--color"
      "always"
      "--config"
      ".rumdl.toml"
    ];

    rumdl-check.options = [
      "--quiet"
      "--color"
      "always"
      "--config"
      ".rumdl.toml"
    ];

    tombi-fmt = {
      command = "${pkgs.tombi}/bin/tombi";
      options = [
        "format"
        "--offline"
        "--diagnostics-format"
        "pretty"
      ];
      includes = [ "*.toml" ];
    };

    tombi-lint = {
      command = "${pkgs.tombi}/bin/tombi";
      options = [
        "lint"
        "--offline"
        "--diagnostics-format"
        "pretty"
      ];
      includes = [ "*.toml" ];
    };

    editorconfig-checker = {
      command = "${pkgs.editorconfig-checker}/bin/editorconfig-checker";
      options = [ "-fix" ];
      includes = [ "*" ];
      priority = 1;
    };

    latexindent = {
      # treefmt passes options literally; expand the cache path in a shell.
      # command = pkgs.writeShellScriptBin "latexindent" ''
      #   exec ${pkgs.lib.getExe config.programs.latexindent.package} \
      #     --cruft="''${XDG_CACHE_HOME:-$HOME/.cache}/latexindent/" \
      #     "$@"
      # '';
      options = [
        "--local=.latexindent.yaml"
        "--modifylinebreaks"
        "--cruft=.cache/latexindent"
      ];
    };
  };

  build.check =
    src:
    llvm.stdenv.mkDerivation {
      name = "treefmt-check";
      inherit src;

      nativeBuildInputs = with pkgs; [
        cmake
        pkg-config
        python3
        gitMinimal
        config.build.wrapper
      ];
      buildInputs = [
        pkgs.mpi
        pkgs.adios2
        pkgs.argparse
        pkgs.hdf5-mpi
        pkgs.nlohmann_json
        llvm.openmp
      ];
      cmakeFlags = [
        "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON"
        "-DBUILD_TESTING=ON"
      ];

      # CMake configures a fresh build/ in the unpacked source, then enters it.
      # Run the formatters in the source tree instead of compiling the project.
      buildPhase = ''
        runHook preBuild
        cd ..
        git init --quiet
        git add .
        git -c user.name=Nix -c user.email=nix@localhost commit -m init --quiet
        treefmt --no-cache
        git --no-pager diff --exit-code
        runHook postBuild
      '';

      installPhase = ''
        runHook preInstall
        touch "$out"
        runHook postInstall
      '';
      dontFixup = true;

      allowSubstitutes = false;
    };
}
