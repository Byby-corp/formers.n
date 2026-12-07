# formers.n: llama.cpp-style inference CLI and FIR lifter written in BybyLang
# on top of the nimformers framework.
#
#   nimble install https://github.com/bobbyshop-vui/formers.n@#head
#
# installs the nimformers-framework package first (it is a Nimble dependency),
# then builds formers-cli and firlift against that installed package.
version       = "0.1.0"
author        = "Nimformers contributors"
description   = "formers-cli and the FIR lifter, built on the nimformers framework"
license       = "MIT"
requires "nim >= 2.0.0"
requires "https://github.com/bobbyshop-vui/nimformers-framework#head"

# Allowlist: sources and the Python package. The executables are built by the
# "after install" hook (the framework dependency is only installed by then) and
# copied into the installed package. Build caches,
# test outputs and weights are never installed.
installFiles = @[
  "LICENSE", "README.md", "Makefile", "nim.cfg",
]
installDirs = @["src", "firlift", "python", "tests", "conformance", "docs"]

proc q(s: string): string = "'" & s & "'"

proc pkgPath(name: string): string =
  ## Directory Nimble installed `name` into (what `import nimformers` resolves
  ## to). Nimble may print "Info:" lines first; the path is the last line.
  let (output, code) = gorgeEx("nimble path " & name)
  let lines = output.strip().splitLines()
  result = lines[^1]
  if code != 0 or result.len == 0 or result[0] != '/':
    raise newException(OSError, name & " is not installed: " & output)

proc make(target: string) =
  exec "make -C " & q(thisDir()) & " " & target &
    " NIMFORMERS_DIR=" & q(pkgPath("nimformers"))

task buildCli, "Build formers-cli and firlift against the installed nimformers":
  make "build FORMERS_NO_ARM64=1"

task test, "Detection test (no weights, no GPU)":
  make "test"

task firTest, "FIR tests (no weights)":
  make "fir-test"

task firLiftTest, "FIR lifter tests":
  make "fir-lift-test"

task smoke, "Tiny random Llama on the GPU":
  make "smoke"

task pythonTest, "Python package tests":
  make "python-test"

after install:
  ## Nimble has installed nimformers (dependency) and copied this package by now.
  ## Build in the source directory against it, then place the executables in the
  ## installed package and on PATH next to the other Nimble binaries.
  make "build FORMERS_NO_ARM64=1"
  let pkg = pkgPath("formers_n")
  let binDir = getEnv("NIMBLE_DIR", getEnv("HOME") & "/.nimble") & "/bin"
  exec "mkdir -p " & q(binDir) & " " & q(pkg & "/firlift")
  if thisDir() != pkg:  # git installs build in a temporary clone
    exec "cp " & q(thisDir() & "/formers-cli") & " " & q(pkg & "/formers-cli")
    exec "cp " & q(thisDir() & "/firlift/firlift") & " " & q(pkg & "/firlift/firlift")
  exec "ln -sf " & q(pkg & "/formers-cli") & " " & q(binDir & "/formers-cli")
  exec "ln -sf " & q(pkg & "/firlift/firlift") & " " & q(binDir & "/firlift")
