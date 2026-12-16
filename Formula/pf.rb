class Pf < Formula
  desc "Ultra-fast local PII redaction & OpenAI/Anthropic privacy proxy (ANE + Metal + SME2)"
  homepage "https://github.com/alexandernicholson/pf"
  head "https://github.com/alexandernicholson/pf.git", branch: "main"
  license "Apache-2.0"

  def install
    system "make"
    bin.install "pf"
    bin.install "scripts/setup.sh" => "pf-setup"
  end

  def caveats
    <<~EOS
      Download the model weights and Apple Silicon ANE Engram Cascade once:
        pf-setup --no-build --model-dir="#{var}/pf/model"

      Then start the local privacy server / OpenAI & Anthropic reverse proxy:
        PF_MODEL="#{var}/pf/model" pf --serve 8080
    EOS
  end

  test do
    assert_predicate bin/"pf", :executable?
    assert_predicate bin/"pf-setup", :executable?
  end
end
