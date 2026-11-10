{ pkgs, ... }: {
  projectRootFile = "flake.nix";

  settings = {
    walk = "git"; # 'auto', 'git', 'jujutsu' or 'filesystem'
    verbose = 1;
    excludes = [
      "*.patch"
      "*.diff"
      "*.aml"
      ".gitattributes"
      ".gitignore"
      "**/shadow/*"
      ".cache/*"
      "build/*"
    ];
  };

  programs =
    let
      clang-tools = pkgs.llvmPackages_22.clang-tools;
    in
    {
      nixfmt = {
        enable = true;
        strict = true;
      };

      jsonfmt.enable = true;

      clang-format = {
        enable = true;
        package = clang-tools;
      };
      clang-tidy = {
        enable = true;
        package = clang-tools;
      };

      nixf-diagnose = {
        enable = true;
        variableLookup = true;
        ignore = [ ];
      };
    };

  settings.formatter = {
    nixfmt.options = [ "--verify" ];

    nixf-diagnose = {
      # Ensure nixfmt cleans up after nixf-diagnose.
      priority = -1;
      excludes = [ ];
    };

    editorconfig-checker = {
      command = "${pkgs.editorconfig-checker}/bin/editorconfig-checker";
      options = [ "-fix" ];
      includes = [ "*" ];
      excludes = [ ];
      priority = 1;
    };
  };

}
