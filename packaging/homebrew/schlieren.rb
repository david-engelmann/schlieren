class Schlieren < Formula
  desc "Standalone white-box safetensors weight-diff, mechanistic audit, and safety workbench"
  homepage "https://github.com/david-engelmann/schlieren"
  version "0.5.0"
  license "Apache-2.0"

  on_macos do
    on_arm do
      url "https://github.com/david-engelmann/schlieren/releases/download/v0.5.0/schlieren-aarch64-apple-darwin.tar.gz"
    end
  end

  on_linux do
    on_intel do
      url "https://github.com/david-engelmann/schlieren/releases/download/v0.5.0/schlieren-x86_64-unknown-linux-gnu.tar.gz"
    end
  end

  def install
    bin.install "schlieren"
  end

  test do
    assert_match "schlieren", shell_output("#{bin}/schlieren --version")
  end
end
