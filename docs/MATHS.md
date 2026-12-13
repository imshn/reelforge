# The maths

Where the quality comes from, briefly.

**Time.** All edit maths uses *flicks* (1/705 600 000 s). Every common frame rate
(23.976 … 120) and audio rate (8 k … 96 k) divides it exactly, so frame and
sample boundaries are integers and cuts never drift (`time.rs`).

**Scaling.** Separable Lanczos-3 with the kernel widened by the downscale
factor (true anti-aliasing), sub-pixel source offsets (panning crops glide
instead of stepping), clamp-to-edge, and clamping of ringing. All in linear
light with premultiplied alpha: a 1-px black/white checkerboard downsamples to
sRGB ≈188 (correct), not 128 (the usual gamma bug) (`dsp/image.rs`).

**Colour.** Decode honours each file's YUV matrix and range with full-chroma
interpolation; encode is BT.709 limited range with matching container tags.
Grading runs in linear light: exposure in stops, contrast pivoting on 18 % grey
in log space, Rec.709-luma-preserving saturation, a soft highlight shoulder
instead of hard clipping, and TPDF dither on the way back to 8-bit so gradients
don't band.

**Blur.** Gaussian via three box blurs with radii chosen to match σ exactly
(Kovesi), O(1) per pixel regardless of radius.

**Captions.** Glyph outlines from an exact Euclidean distance transform
(Felzenszwalb–Huttenlocher), so strokes are perfectly round at any width;
soft shadows; pop-in uses an ease-out-back curve; zoom ramps use Perlin's
smootherstep (zero velocity and acceleration at both ends).

**Loudness.** ITU-R BS.1770-4 K-weighting derived for any sample rate,
400 ms blocks with 75 % overlap, absolute (-70 LUFS) and relative (-10 LU)
gating; verified against EBU Tech 3341 (−23 dBFS 1 kHz → −23.0 LUFS). True
peak by 4× Kaiser-windowed polyphase oversampling. The limiter's gain is a
sliding minimum followed by a moving average, which provably never lets a
sample past the ceiling and never distorts; normalisation iterates gain →
limit → measure until it lands within 0.2 LU.

**Silence / speech.** Adaptive threshold between the noise floor (10th
percentile of 10 ms RMS) and speech level (90th), 3 dB hysteresis, minimum
pause length and padding.

**Ducking.** Side-chain gain from speech activity with attack/release
one-pole smoothing run forwards *and* backwards, so music dips just before the
first word instead of after it.

**Beats.** Spectral-flux onset envelope, tempo by autocorrelation with a
log-Gaussian prior around 120 BPM, beats by dynamic programming (Ellis 2007).

**Shot changes.** HSV histogram Bhattacharyya distance mixed with luma
difference; a cut is a robust outlier (median + 6·MAD) against its neighbours.

**Subject tracking (reframe).** Spectral-residual saliency (Hou & Zhang),
skin-tone likelihood in YCbCr and motion energy, fused with a centre prior;
position = centroid of the squared map, confidence = mass concentration.
The path is smoothed per shot by a constant-velocity Kalman filter plus
Rauch–Tung–Striebel backward pass (uses future frames too), with measurement
noise scaled by confidence, then a dead zone so the virtual camera holds still
for small movements and glides for real ones.

**Highlight scoring.** Each sentence gets a z-scored blend of loudness vs the
speaker's median, speaking pace, hook words, questions and numbers, minus
filler ratio, which drives the built-in director and is given to the LLM.
