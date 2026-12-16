#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
#include <atomic>
#include <vector>

struct Fifo {
    juce::AbstractFifo f { 1 << 19 }; std::vector<float> d = std::vector<float>(1 << 19);
    void push(const float* s, int n) { auto w = f.write(n);
        int i = 0; w.forEach([&](int k) { d[(size_t)k] = s[i++]; }); }
    int pop(float* t, int n) { auto r = f.read(n);
        int i = 0; r.forEach([&](int k) { t[i++] = d[(size_t)k]; }); return i; }
};

class Proc : public juce::AudioProcessor, private juce::Thread {
public:
    Proc() : AudioProcessor(BusesProperties().withInput("In", juce::AudioChannelSet::stereo(), true)
        .withOutput("Out", juce::AudioChannelSet::stereo(), true)), Thread("net") {}
    ~Proc() override { stopThread(4000); }

    void setReference(const juce::String& p) { const juce::ScopedLock l(lock); ref = p; dirty = true; }
    juce::String getReference() { const juce::ScopedLock l(lock); return ref; }
    std::atomic<bool> connected { false }, loading { false }, failed { false };
    std::atomic<float> inDb { 0.0f }, outDb { 0.0f }, inLevel { 0.0f }, outLevel { 0.0f };

    void prepareToPlay(double sampleRate, int block) override {
        stopThread(4000);
        sr = sampleRate; in.f.reset(); out.f.reset(); primed = false;
        mono.assign((size_t)block, 0.0f);
        lp.coefficients = juce::dsp::IIR::Coefficients<float>::makeLowPass(sr, 7500.0f);
        lp.reset();
        setLatencySamples((int)sr); // +-1 detik, lihat README
        dirty = true; startThread();
    }
    void releaseResources() override { stopThread(4000); }

    void processBlock(juce::AudioBuffer<float>& b, juce::MidiBuffer&) override {
        const int n = juce::jmin(b.getNumSamples(), (int)mono.size());
        for (int i = 0; i < n; ++i) {
            float x = b.getSample(0, i);
            if (b.getNumChannels() > 1) x = 0.5f * (x + b.getSample(1, i));
            mono[(size_t)i] = lp.processSample(x);
        }
        const float gi = juce::Decibels::decibelsToGain(inDb.load()); float pi = 0.0f;
        for (int i = 0; i < n; ++i) { mono[(size_t)i] *= gi; pi = juce::jmax(pi, std::abs(mono[(size_t)i])); }
        inLevel = pi; outLevel = 0.0f;
        in.push(mono.data(), n);
        b.clear();
        // cadangan 0.25 dtk supaya tidak putus-putus
        if (!primed && out.f.getNumReady() > (int)(sr * 0.25)) primed = true;
        if (!primed) return;
        if (out.pop(b.getWritePointer(0), n) < n) primed = false;
        b.applyGain(0, 0, n, juce::Decibels::decibelsToGain(outDb.load()));
        outLevel = b.getMagnitude(0, 0, n);
        if (b.getNumChannels() > 1) b.copyFrom(1, 0, b, 0, 0, n);
    }

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "LR Voice Clone"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 1.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}
    void getStateInformation(juce::MemoryBlock& m) override {
        auto s = getReference() + "\n" + juce::String(inDb.load()) + "\n" + juce::String(outDb.load());
        m.replaceAll(s.toRawUTF8(), s.getNumBytesAsUTF8()); }
    void setStateInformation(const void* d, int n) override {
        auto a = juce::StringArray::fromLines(juce::String::fromUTF8((const char*)d, n));
        setReference(a[0]); inDb = a[1].getFloatValue(); outDb = a[2].getFloatValue(); }

private:
    static bool send(juce::StreamingSocket& s, char type, const void* d, int bytes) {
        return s.write(&type, 1) == 1 && s.write(&bytes, 4) == 4 && s.write(d, bytes) == bytes;
    }
    static bool recv(juce::StreamingSocket& s, void* d, int bytes) {
        return s.waitUntilReady(true, 15000) == 1 && s.read(d, bytes, true) == bytes;
    }
    bool waitReply(juce::StreamingSocket& s, char& ok) {
        while (!threadShouldExit() && !dirty) {
            const int r = s.waitUntilReady(true, 100);
            if (r < 0) return false;
            if (r == 1) return s.read(&ok, 1, true) == 1;
        }
        return false;
    }
    void run() override {
        constexpr int N = 8000; // 0.5 dtk pada 16 kHz
        const double ratio = sr / 16000.0;
        const int need = (int)(N * ratio);
        std::vector<float> host((size_t)need), a((size_t)N), y((size_t)N), back((size_t)need);
        juce::LagrangeInterpolator down, up;
        juce::StreamingSocket sock;
        while (!threadShouldExit()) {
            if (!sock.isConnected()) {
                connected = false;
                if (!sock.connect("127.0.0.1", 47800, 500)) { wait(1000); continue; }
                dirty = true;
            }
            connected = true;
            if (dirty.exchange(false)) {
                auto p = getReference(); char ok = 0;
                if (p.isNotEmpty()) {
                    loading = true; failed = false;
                    const bool done = send(sock, 'R', p.toRawUTF8(), (int)p.getNumBytesAsUTF8()) && waitReply(sock, ok);
                    loading = false;
                    if (!done) { sock.close(); continue; }
                    failed = ok == 0;
                }
            }
            if (in.f.getNumReady() < need) { wait(5); continue; }
            // buang antrean lama agar latensi tidak menumpuk
            while (in.f.getNumReady() > need * 3) in.pop(host.data(), need);
            in.pop(host.data(), need);
            down.process(ratio, host.data(), a.data(), N, need, 0);
            if (!(send(sock, 'A', a.data(), N * 4) && recv(sock, y.data(), N * 4))) { sock.close(); continue; }
            up.process(1.0 / ratio, y.data(), back.data(), need, N, 0);
            out.push(back.data(), need);
        }
    }
    Fifo in, out; std::vector<float> mono; juce::dsp::IIR::Filter<float> lp;
    double sr = 48000; bool primed = false;
    juce::CriticalSection lock; juce::String ref; std::atomic<bool> dirty { false };
};

const juce::Colour cyan(0xff22d3ee), violet(0xffa855f7), dim(0xff8b93b8);

struct Look : juce::LookAndFeel_V4 {
    Look() {
        setColour(juce::TextButton::buttonColourId, juce::Colour(0xff252a55));
        setColour(juce::ToggleButton::tickColourId, cyan);
    }
    void drawRotarySlider(juce::Graphics& g, int x, int y, int w, int h, float pos,
                          float a0, float a1, juce::Slider&) override {
        auto r = juce::Rectangle<int>(x, y, w, h).toFloat().reduced(8);
        const float rad = juce::jmin(r.getWidth(), r.getHeight()) * 0.5f, ang = a0 + pos * (a1 - a0);
        const auto c = r.getCentre();
        juce::Path back, val;
        back.addCentredArc(c.x, c.y, rad, rad, 0, a0, a1, true);
        val.addCentredArc(c.x, c.y, rad, rad, 0, a0, ang, true);
        const juce::PathStrokeType st(5.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded);
        g.setColour(juce::Colour(0xff252a55)); g.strokePath(back, st);
        g.setGradientFill({ violet, r.getX(), c.y, cyan, r.getRight(), c.y, false }); g.strokePath(val, st);
        g.setColour(juce::Colour(0xff171b38)); g.fillEllipse(juce::Rectangle<float>(rad * 1.4f, rad * 1.4f).withCentre(c));
        g.setColour(juce::Colours::white);
        g.drawLine({ c, c.getPointOnCircumference(rad * 0.62f, ang) }, 3.0f);
    }
};

class Editor : public juce::AudioProcessorEditor, public juce::FileDragAndDropTarget, private juce::Timer {
public:
    explicit Editor(Proc& pr) : AudioProcessorEditor(pr), p(pr) {
        setLookAndFeel(&look);
        for (auto* c : std::initializer_list<juce::Component*>{ &consent, &load, &input, &output }) addAndMakeVisible(c);
        knob(input, p.inDb); knob(output, p.outDb);
        consent.setToggleState(p.getReference().isNotEmpty(), juce::dontSendNotification);
        load.setEnabled(consent.getToggleState());
        consent.onClick = [this] { load.setEnabled(consent.getToggleState()); };
        load.onClick = [this] {
            chooser = std::make_unique<juce::FileChooser>("Audio referensi", juce::File(), "*.wav;*.flac;*.mp3;*.ogg;*.aiff");
            chooser->launchAsync(juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                [this](const juce::FileChooser& fc) {
                    if (fc.getResult().existsAsFile()) p.setReference(fc.getResult().getFullPathName()); });
        };
        setSize(620, 420); startTimerHz(30);
    }
    ~Editor() override { setLookAndFeel(nullptr); }
    bool isInterestedInFileDrag(const juce::StringArray&) override { return consent.getToggleState(); }
    void filesDropped(const juce::StringArray& f, int, int) override { p.setReference(f[0]); }

    void paint(juce::Graphics& g) override {
        g.setGradientFill({ juce::Colour(0xff151a3a), 0, 0, juce::Colour(0xff07080f), 0, 420, false });
        g.fillAll();
        g.setFont(juce::Font(28.0f, juce::Font::bold));
        g.setGradientFill({ cyan, 24, 0, violet, 320, 0, false });
        g.drawText("LR VOICE CLONE", 24, 16, 360, 34, juce::Justification::left);
        g.setFont(13.0f);
        const bool on = p.connected;
        g.setColour(on ? juce::Colours::limegreen : juce::Colours::red); g.fillEllipse(470, 28, 10, 10);
        g.setColour(dim); g.drawText(on ? "Engine aktif" : "Engine mati", 488, 23, 110, 20, juce::Justification::left);

        const juce::Rectangle<float> card(24, 66, 572, 110);
        g.setColour(juce::Colour(0xff111429)); g.fillRoundedRectangle(card, 12);
        g.setColour(violet.withAlpha(0.6f)); g.drawRoundedRectangle(card, 12, 1.5f);
        const auto ref = p.getReference();
        g.setColour(juce::Colours::white); g.setFont(17.0f);
        g.drawText(ref.isEmpty() ? "Tarik file suara ke sini" : juce::File(ref).getFileName(),
                   card.reduced(16).withHeight(40), juce::Justification::centred, true);
        g.setColour(p.failed ? juce::Colours::orange : dim); g.setFont(13.0f);
        g.drawText(p.failed ? "Gagal membaca file" : p.loading ? "Menganalisis suara..." : ref.isEmpty() ? "Durasi bebas"
                   : on ? "Referensi siap" : "Jalankan engine dulu",
                   card.reduced(16).withTrimmedTop(50), juce::Justification::centred);
        meter(g, 24, "IN", inShown); meter(g, 572, "OUT", outShown);
    }
    void resized() override {
        consent.setBounds(160, 188, 320, 28); load.setBounds(190, 222, 240, 38);
        input.setBounds(110, 275, 140, 130); output.setBounds(370, 275, 140, 130);
    }
private:
    void knob(juce::Slider& s, std::atomic<float>& v) {
        s.setSliderStyle(juce::Slider::RotaryVerticalDrag);
        s.setTextBoxStyle(juce::Slider::TextBoxBelow, false, 80, 18);
        s.setRange(-24.0, 24.0, 0.1); s.setValue(v.load(), juce::dontSendNotification);
        s.setTextValueSuffix(" dB"); s.setDoubleClickReturnValue(true, 0.0);
        s.onValueChange = [&s, &v] { v = (float)s.getValue(); };
    }
    void meter(juce::Graphics& g, float x, const char* name, float v) {
        g.setColour(juce::Colour(0xff1b1f3d)); g.fillRoundedRectangle(x, 196, 24, 184, 5);
        const float h = 184.0f * juce::jlimit(0.0f, 1.0f, (juce::Decibels::gainToDecibels(v) + 60.0f) / 60.0f);
        g.setGradientFill({ violet, x, 380, cyan, x, 196, false }); g.fillRoundedRectangle(x, 380 - h, 24, h, 5);
        g.setColour(dim); g.setFont(12.0f); g.drawText(name, (int)x - 4, 386, 32, 16, juce::Justification::centred);
    }
    void timerCallback() override {
        inShown = juce::jmax(p.inLevel.load(), inShown * 0.85f);
        outShown = juce::jmax(p.outLevel.load(), outShown * 0.85f);
        repaint();
    }
    Proc& p; Look look; float inShown = 0, outShown = 0;
    juce::ToggleButton consent { "Saya punya izin dari pemilik suara ini" };
    juce::TextButton load { "Upload audio referensi" };
    juce::Slider input, output; std::unique_ptr<juce::FileChooser> chooser;
};

juce::AudioProcessorEditor* Proc::createEditor() { return new Editor(*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Proc(); }
