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
          # dependencies in pyproject.toml are named after their nixpkgs attributes
          mkShell = p: {
            packages = [
              (p.python313.withPackages (
                ps:
                map (name: ps.${name}) (project.dependencies ++ dependency-groups.dev)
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
