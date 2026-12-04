{ pkgs ? import <nixpkgs> {} }:
pkgs.mkShell {
  buildInputs = with pkgs; [
    python3
    python3Packages.pip
  ];

  shellHook = ''
    python -m venv .venv
    source .venv/bin/activate
  '';
}