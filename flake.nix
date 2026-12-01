{
  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs/nixos-unstable";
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
    flake-parts.lib.mkFlake { inherit inputs; } {
      systems = [ "x86_64-linux" ];
      imports = [
        inputs.treefmt-nix.flakeModule
        inputs.devshell.flakeModule
      ];

      perSystem =
        { pkgs, system, ... }:
        let
          inherit (pkgs.lib.importTOML ./pyproject.toml) project dependency-groups;
          rocmPkgs = import nixpkgs {
            inherit system;
            config = {
              allowUnfree = true;
              rocmSupport = true;
            };
          };
          cudaPkgs = import nixpkgs {
            inherit system;
            config = {
              allowUnfree = true;
              cudaSupport = true;
              # cudnnSupport = true;
            };
          };
          # dependencies in pyproject.toml are named after their nixpkgs
          # attributes, except these
          renamed.pygobject = "pygobject3";
          # GTK 4 and what it is introspected through
          typelibs = with pkgs; [
            gtk4
            pango
            gdk-pixbuf
            harfbuzz
            graphene
            glib
            gobject-introspection
          ];
          mkShell = p: {
            env = [
              {
                name = "GI_TYPELIB_PATH";
                value = pkgs.lib.makeSearchPathOutput "out" "lib/girepository-1.0" typelibs;
              }
              {
                name = "XDG_DATA_DIRS";
                prefix = "${pkgs.gtk4}/share/gsettings-schemas/${pkgs.gtk4.name}";
              }
            ];
            packages = [
              (p.python313.withPackages (
                ps:
                map (name: ps.${renamed.${name} or name}) (project.dependencies ++ dependency-groups.dev)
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
          devshells.default = mkShell rocmPkgs;
          devshells.cuda = mkShell cudaPkgs;

          treefmt.config = {
            programs = {
              ruff-format.enable = true;
              nixfmt.enable = true;
            };
          };
        };
    };
}
