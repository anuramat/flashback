{
  inputs = {
    # these two are locked to the revisions that /etc/nixos has them at
    nixpkgs.url = "github:nixos/nixpkgs/nixos-26.11";
    # what the ROCm stack is taken from there: its nixpkgs-unstable-slow
    nixpkgs-rocm.url = "github:nixos/nixpkgs/nixos-unstable";
    flake-parts.url = "github:hercules-ci/flake-parts";
    treefmt-nix.url = "github:numtide/treefmt-nix";
    devshell.url = "github:numtide/devshell";
  };

  outputs =
    inputs@{
      flake-parts,
      nixpkgs,
      ...
    }:
    let
      inherit (nixpkgs) lib;
      inherit (lib.importTOML ./pyproject.toml) project dependency-groups;
      # dependencies in pyproject.toml are named after their nixpkgs
      # attributes, except these
      renamed.pygobject = "pygobject3";
      dependencies = ps: map (name: ps.${renamed.${name} or name});
      # GTK 4 and what it is introspected through
      typelibs =
        pkgs: with pkgs; [
          gtk4
          pango
          gdk-pixbuf
          harfbuzz
          graphene
          glib
          gobject-introspection
        ];
      # the two commands; its `panel` is darktable/flashback.lua with the
      # commands that it runs filled in
      package =
        pkgs:
        pkgs.python313Packages.buildPythonApplication (final: {
          pname = project.name;
          inherit (project) version;
          src = ./.;
          pyproject = true;
          build-system = [ pkgs.python313Packages.hatchling ];
          dependencies = dependencies pkgs.python313Packages project.dependencies;
          nativeBuildInputs = [
            pkgs.wrapGAppsHook4
            pkgs.gobject-introspection
          ];
          buildInputs = typelibs pkgs;
          dontWrapGApps = true;
          preFixup = ''makeWrapperArgs+=("''${gappsWrapperArgs[@]}")'';
          passthru.panel = pkgs.replaceVars ./darktable/flashback.lua {
            flashback = lib.getExe' final.finalPackage "flashback";
            jq = lib.getExe pkgs.jq;
          };
        });
    in
    flake-parts.lib.mkFlake { inherit inputs; } {
      systems = [ "x86_64-linux" ];
      imports = [
        inputs.treefmt-nix.flakeModule
        inputs.devshell.flakeModule
      ];

      # `flashback`, built from the package set that it is applied to
      flake.overlays.default = final: _: { flashback = package final; };

      perSystem =
        { pkgs, system, ... }:
        let
          rocmPkgs = import nixpkgs rec {
            inherit system;
            config = {
              allowUnfree = true;
              rocmSupport = true;
            };
            # as in /etc/nixos, so that torch is the derivation that is built there
            overlays = [
              (_: _: { inherit (import inputs.nixpkgs-rocm { inherit system config; }) rocmPackages; })
            ];
          };
          cudaPkgs = import nixpkgs {
            inherit system;
            config = {
              allowUnfree = true;
              cudaSupport = true;
              # cudnnSupport = true;
            };
          };
          mkShell = p: {
            env = [
              {
                name = "GI_TYPELIB_PATH";
                value = lib.makeSearchPathOutput "out" "lib/girepository-1.0" (typelibs pkgs);
              }
              {
                name = "XDG_DATA_DIRS";
                prefix = "${pkgs.gtk4}/share/gsettings-schemas/${pkgs.gtk4.name}";
              }
            ];
            packages = [
              (p.python313.withPackages (
                ps:
                dependencies ps (project.dependencies ++ dependency-groups.dev)
                ++ [
                  (ps.mkPythonEditablePackage {
                    pname = project.name;
                    inherit (project) version scripts;
                    root = "$PRJ_ROOT/src";
                  })
                ]
              ))
              pkgs.pyright
              pkgs.ruff
              pkgs.just
            ];
          };
        in
        {
          devshells.rocm = mkShell rocmPkgs;
          devshells.cuda = mkShell cudaPkgs;
          packages.rocm = package rocmPkgs;
          packages.cuda = package cudaPkgs;

          treefmt.config = {
            programs = {
              ruff-format.enable = true;
              nixfmt.enable = true;
            };
          };
        };
    };
}
