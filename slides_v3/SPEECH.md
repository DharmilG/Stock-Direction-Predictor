# V3 presentation speech — 21 slides

Target: 12–15 minutes. Rule: say "target" for any number not measured.

---

## 1 — From one model to a research stack (0:00–0:40)
"Good morning. This is V3 of our NSE direction project.

V2 answered one question: can a tabular model beat the majority class?
It could not. V3 asks a better question: can we add two more readers —
one that reads news, and one that reads the chart?

We keep the baseline. We add a nine-step fine-tuning plan.
And we add a separate vision lane. Three readers. One decision."

## 2 — Baseline still wins (0:40–1:20)
"This is the honest starting point.

LightGBM scored 47.14 percent. The majority rule scored 47.85.
AUC 0.554, MCC 0.037, ECE 0.042. Every trading bucket lost money after costs.

The lesson is not stop. The lesson is keep the ledger, add lanes.
So we did not erase V2."

## 3 — What the numbers mean (1:20–2:30)
"Let me explain the four tests, because they answer different questions.

AUC measures ranking. Imagine one true UP row and one true non-UP row.
AUC is the chance the model scores the UP row higher.
Random is 0.5. Our 0.554 is barely above random.

MCC uses all four confusion cells: true positives, true negatives,
false positives, false negatives. It runs from minus one to plus one.
Zero means no relationship. Our 0.037 means almost no relationship.
It stays honest when classes are unbalanced, which matters here,
because FLAT is only about seven percent of rows.

ECE checks confidence. Split predictions into bins, say 0.5 to 0.6.
Compare average confidence with real accuracy in each bin.
Our ECE 0.042 means about a four percentage-point gap.
If the model says 90 percent confident, it is not quite right 90 percent of the time.

Economics is the money test. We trade the signal and subtract commission,
slippage and impact. V2 lost money in every bucket. Best Sharpe was minus 0.28.
Costs around 0.024 percent per trade beat an edge around 0.012 percent.

Accuracy can lie. These four tests cannot."

## 4 — Add two readers (2:30–3:05)
"Numbers alone left signal on the table.

Text: a fine-tuned LLM reads news and context.
Numbers: LightGBM keeps its tabular edge.
Image: a vision model reads the candlestick chart.

Three readers, one gate, one decision."

## 5 — Whole-system architecture (3:05–3:45)
"This is the full picture.

OHLCV, news and calendar become 136 features. LightGBM gives probabilities.
The LLM lane runs steps one to nine and gives a vote.
The CV lane gives a pattern and a direction from the image.
All three meet at the gate. The dashboard shows the result.
Nothing looks into the future."

## 6 — Ownership (3:45–4:10)
"Who owns what?

Numbers: LightGBM, serving.
Text: the fine-tuned LLM, in steps one to nine.
Image: ResNet18 with two heads, isolated.

CV stays isolated. Its vote waits for the gate. It never enters training features."

## 7 — Nine steps (4:10–4:50)
"Nine steps. Each step runs one thousand to fifteen hundred iterations.

Step one, base adaptation, is complete.
Steps two to five are fine-tuning: format, context, corpus, reasoning.
Step six is training on our custom dataset.
Steps seven, eight and nine are validate, test and predict.

The dashboard shows steps two to nine because step one is done."

## 8 — Steps two to five (4:50–5:20)
"Four fine-tuning steps. Each has an exit gate.

Format: fix the prompt structure so the JSON vote parses.
Context: pack news, date and rules with no truncation.
Corpus: teach the model NSE language with our 190,000 text rows.
Reasoning: shape a short evidence trail so votes are stable.

A step that fails its gate does not move on."

## 9 — Corpus, format, context, reasoning (5:20–6:20)
"Let me define these four knobs clearly.

Corpus means the body of text we learn from. Ours is about 190,000 rows:
NSE announcements, GDELT documents, BigQuery events, and news scored by FinBERT.
In easy words: corpus is the set of books we read before the exam.

Format fine-tuning teaches the exact output contract — JSON vote, allowed labels,
parse rules and retries. Iterations: one thousand to fifteen hundred.
Exit gate: output parses cleanly.

Context fine-tuning teaches the model to hold news, date and rules together
inside its window without losing the tail. Same iteration budget.
Exit gate: no truncation.

Corpus fine-tuning continues training on our domain text, so the model learns
ticker names, event phrases and NSE vocabulary. Exit gate: it matches our events.

Reasoning fine-tuning shapes the short evidence trail before the vote.
A leakage scanner checks that reasoning never uses future information.
Exit gate: stable votes across repeats.

These four are the fine-tuning phase. Step six is different."

## 10 — Step six: probe and train (6:20–6:55)
"Step six probes first, trains second, ships last.

We test different LLM formats and versions to find what behaves best.
Then we train on the custom dataset. Then validate, test and predict.

Our target after fine-tuning is about 55 percent accuracy.
Say it with me: target, not measured. It is the gate we are working toward."

## 11 — Step six in detail (6:55–7:25)
"Here is the bridge from fine-tuning to a serving vote.

Probe formats and versions. Train on the custom dataset.
Validate on the holdout. Test on sealed data. Then predict.

The probe comes first because a wrong format wastes the whole training run.
The target is 55 percent. It is a gate, not a promise."

## 12 — Dashboard steps (7:25–7:50)
"The dashboard shows eight steps because step one is complete.

Steps two to five show fine-tuning.
Step six shows training, the probe, validation and testing.
Steps seven and eight show the gate and integration.
Step nine shows serving, drift and the ledger.

Progress is visible. No black box."

## 13 — CV: why images (7:50–8:20)
"A trader reads the chart before reading any table. Shape comes first.

We test that directly: feed the model a picture of the chart.
And we make the read inspectable with GradCAM — an attention map.
We can see where the model looked."

## 14 — How we make the image (8:20–8:55)
"We start from our own OHLCV parquet files. No network call at train time.

Take sixty candles ending at day T.
Draw them with mplfinance — a Python chart library.
In easy words: give it open, high, low, close rows, and it returns a candlestick
picture, like a trading app shows.

Pillow and OpenCV resize and process the picture to 224 by 224 pixels.
That is 50,176 pixels.

The label is not in the picture. It comes from the next five sessions.
Image ends at T; answer lives at T+1 to T+5. That is how we avoid leakage."

## 15 — How a CNN scans an image (8:55–9:20)
"This is how the vision model reads that picture.

The image is 224 by 224 by three — height, width, red-green-blue.

A small filter slides across it like a window.
At each stop it multiplies pixel values by weights and sums them into one number.
Early filters catch edges and colours. Deeper ones combine those into candles,
peaks and troughs.

Pooling shrinks the map. ReLU keeps positive signals.
The last map is seven by seven by 512, averaged into a 512-number vector.
Two small heads read it: six patterns, three directions.

Explanation is on the next slide."

## 16 — The scan, explained (9:20–10:00)
"Short version, in the same voice:

Read pixels. Find edges. Find shapes.
Slide the filter. Keep the strongest signals.
Shrink the map. Average into 512 numbers.
Vote on pattern. Vote on direction.
Show the heatmap. Trust the evidence.

Specs: ResNet18, pretrained on ImageNet, frozen.
About 11.7 million parameters, never updated.
The context is sixty candles inside 224 by 224 pixels — no tokens.
GradCAM on layer four gives the attention map."

## 17 — CV architecture diagram (10:00–10:25)
"One more view, focused only on the vision model.

Chart in. Frozen ResNet18. 512-number vector.
Two heads: pattern and direction.
Gradients from layer four produce the heatmap.

Specs follow."

## 18 — CV spec (10:25–10:55)
"Backbone: ResNet18, ImageNet pretrained, frozen.
We remove the final fully connected layer and keep 512 numbers.
Heads: six patterns, three directions.
Fine-tuning updates only the direction head, with class weights,
because the neutral class is small.

The pixel view: resize, normalize, convolution maps, vector, heads.
There is no token context. The context is the picture: sixty sessions.

Chart library mplfinance draws candles. Pillow resizes. OpenCV overlays heatmap."

## 19 — CV results (10:55–11:25)
"Pattern accuracy 95.8 percent. The model learned chart shapes.

Direction accuracy 47.2 percent, AUC 0.564 on a chronological holdout.
That is weak. The holdout is a little optimistic because the checkpoint
was trained before we fixed the split. A clean retrain is next.

Honest reading: shape is learned. Direction is not yet."

## 20 — CV vote after the gate (11:25–11:50)
"LightGBM gives probabilities. The LLM gives a vote.
The CV model gives a pattern and a direction — but its vote is pending.

It joins only after fine-tuning and training complete, and only after the gate.
Isolation holds. CV never enters training features."

## 21 — Status and outcome (11:50–12:20)
"Done: V2 baseline, CV lane, nine-step plan.
In progress: steps one to six, LLM fine-tune.
Next: gate, integration, monitoring, then the CV vote.

Deliverables: paper, poster, repository.
Thank you. Questions?"

---

## Likely questions and short answers

**What is AUC?** Ranking quality. Random is 0.5. Ours is 0.554, so weak.

**What is MCC?** Correlation between prediction and truth using all confusion cells. Zero is random. Ours is 0.037.

**What is ECE?** Confidence minus accuracy, averaged. Ours is 0.042, about four points.

**Why did V2 lose money?** Costs ~0.024% per trade beat the edge ~0.012%.

**What is a corpus?** The body of text used for fine-tuning. Ours is ~190k NSE rows.

**What does mplfinance do?** Turns OHLCV rows into candlestick pictures. Easy words: it is the chart-drawing library.

**What is GradCAM?** It highlights which pixels drove the prediction. It lets us inspect, not just trust.

**Why is ResNet18 frozen?** Only 3,220 images. Too few to train from scratch; pretrained filters already know edges and shapes.

**Why keep CV separate?** It has less information than the tabular model. Its vote must earn a place through the gate.
