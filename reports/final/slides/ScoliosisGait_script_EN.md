# Speaker Script (English)

Main talk: slides 1–19. Slides 20–24 are backup.
Lines are broken at breathing points, and a blank line is a short pause. Lines that start with `>` are Q&A notes and are not read.
The read-aloud version, `ScoliosisGait_script_EN_spoken.md`, is generated from this file by `make_spoken.py`. Edit this file, then run that script and `build_slides.py`.

## Slide 1: Can Real Spine Curves Improve Gait-Based Scoliosis Screening?

Hi everyone.
This is our AIMI final project, by Yu-An Tang and Shiang-Yu Hou.

Our question is simple.
If we take spine curves from real X-rays
and turn them into synthetic walking data,
does scoliosis screening get better?

## Slide 2: Outline

The talk has five parts.

The grey blocks are what we did and what we found,
including the parts that failed.

The red block is what is still open:
which test we should trust, and what comes next.

## Slide 3: Screening Gets Worse When Patients Are Rare

Scoliosis is a sideways curve of the spine,
and it affects about 2 to 4 percent of adolescents.
Finding it early matters, because a brace can slow it down.

It is usually confirmed with an X-ray.
A walking video needs no radiation,
so it is attractive for large-scale screening.

The problem is that patients are rare.

On the left are published numbers for ScoNet-MT,
the network we also use.
When negatives go from twice to sixteen times each patient class,
accuracy falls from 95.2%
to 49.5%.

On the right is our own model, trained on real data only.
Each dot is one training seed.
Its overall accuracy is 74.8%,
but that number hides a problem.

Negative cases are almost always correct.
But for the neutral class, the borderline cases,
the model finds only 24.1%.

That matters, because these are the people
we most want to catch early.

So our research question is:
can synthetic gait, built from real spine curves,
fill in these rare classes?

> **Q&A: What does neutral mean?**
> - Borderline cases, with a Cobb angle around 10 degrees. The official training split has 74 positive, 74 neutral and 596 negative sequences.

## Slide 4: Two Ways to Turn a Spine Curve into a Gait Silhouette

Both of our methods start from a curve measured on a real X-ray.
We turn it into a 3D spine with 17 vertebrae.

Then there are two routes.

Route A is fully synthetic.
We bend a 3D body model, make it walk,
and render the silhouette.
We call this the synthetic body.

Route B starts from a real person.
We take real silhouettes of negative subjects
and shift the trunk by the amount the spine would move.
We call this HYB-02, where "hybrid" means
real gait plus a computed deformation.

So in route B, the walking itself stays real.
Only the body shape changes.

Both routes produce the same number of sequences, 537,
so any difference later is not about the amount of data.

> **Q&A: Can test subjects leak into HYB-02?**
> - All source clips come from the training set, and the check found no test sequence. The official split is by sequence, though, so the same person could still appear on both sides.

## Slide 5: How HYB-02 Warps a Real Silhouette

HYB-02 is our main method, so let us go through it step by step.

First, we take a real walking clip
of a student who was labeled negative.

Second, we take a real spine curve from an X-ray
and scale it to a target angle.

Third, we shift the silhouette.
At every height of the trunk, the spine tells us
how far to move the pixels to the side.
The shoulders tilt, and the outline of the ribs changes too.
The legs, the top of the head and the walking rhythm stay the same.

Fourth, the clip gets a new label from its target angle.
From 0 to 5 degrees it stays negative.
From 8 to 12 it is neutral,
and from 15 to 45 it is positive.

This last step explains why we need zero warp.
Zero warp uses the same clip and the same new label,
but nothing moves at all.
If it works equally well, the shape is not the reason.

Sine warp is the second control.
It uses an ideal, smooth curve instead of the X-ray curve.

> **Q&A: Is the new label correct?**
> - It is a label by design, from the target angle. The student was not a patient, so we cannot check that a real patient would look like this.
> **Q&A: How many students are used?**
> - 486 different negative training clips. 51 of them are used twice to reach 537. We count clips, not students.

## Slide 6: The Warp Moves the Body by Only a Few Pixels

What does the warp look like?

The person on the left is a drawing, not a student,
but the warp is done by our real code.
The red pixels are the ones that changed.
At 10 degrees you can hardly see it.
At 30 degrees the trunk moves by about 3 pixels.

The chart on the right shows our real clips.
In a picture that is 64 pixels wide,
a neutral clip moves by about 1.3 pixels,
and a positive clip by about 3.6 pixels.
And this is after we enlarge the shift 1.65 times.

Also, the sine warp moves a little less than HYB-02.
So the two differ in size as well as in shape.

> **Q&A: Why not show a real silhouette?**
> - Our project rules do not allow publishing silhouettes from the data set. The drawing uses an ideal sine curve in frontal view, and its shifts are close to the sine warp averages.
> **Q&A: Why 1.65?**
> - It is a fixed setting in our code. An earlier version, HYB-01, moved positive clips by only about 1.5 pixels and its curve classes were near chance. An AI assistant set the number when it wrote the code and gave no reason. There is no clinical basis for it, and we found no test of other values.

## Slide 7: What We Planned and What We Changed

Before the results, we want to be clear about our original plan,
because this project changed a lot on the way.

In November, we planned only route A.
The goal was simple:
adding synthetic bodies should beat repeating the real cases.
It did not, so we added route B.

We also changed the spine model.
The plan used only the frontal curve.
A frontal curve has no rotation,
so we built a 3D spine and let the ribs and shoulders move.

Then we added two controls, zero warp and sine warp.
They help us see whether the spine shape itself matters.

We also added a second way to test,
because we found that training and testing used different lengths.

Two changes are not improvements, and we want to say so.

First, we planned to look at the test set only once, at the end.
In fact, we saw the scores several times.
So all of our results are exploratory.

Second, some experiments are not finished.
We planned to compare several class ratios
and to try a stronger baseline.
The data and settings are ready, but there are no results.
So we cannot say what happens when patients are even rarer.

> **Q&A: Which planned experiments are missing?**
> - E5 (class ratios 1:1:2, 1:1:4 and 1:1:16) and E8 (a stronger baseline with an extra neutral branch) have no results. E6 (synthetic only) was used only as pretraining for E15. Of the planned E7 ablations, only the one with synthetic negatives has results.
> **Q&A: Why were they not finished?**
> - After naive mixing failed, we paused the remaining runs on December 18 and fixed the synthesis first. We did not go back to them.
> **Q&A: Did synthetic pretraining help?**
> - No. E15 reaches 80.9 ± 4.3% Macro F1, against 82.2 ± 1.2% for repeat real.

## Slide 8: The Geometry Improved, but Only in Simulation

Before training, we checked the geometry,
because bad shapes would make the later results meaningless.

On the left, we recover the 3D pose of a spine from a projection.
Using CT density instead of a binary mask
cuts the rotation error from 22.9 to 10.0 degrees.

The chart on the right is not accuracy.
It is the share of bodies that keep the full bend.
Here we let the ribs and shoulders move with the spine.
Without this, large curves damage the body mesh,
and we have to weaken the deformation.
With it, the share rises from 46.9%
to 74.1%.
So HYB-02 also moves the ribs and shoulders.

But please read this slide carefully.
The left side is a simulation with only 5 spine templates,
not clinical X-rays.
And better geometry does not mean better screening.

> **Q&A: Which codes does the report use?**
> - Spine only is E12, and ribs and shoulders is E13. HYB-02 uses the E13 movement.
> **Q&A: What are the 180 simulations?**
> - Each bar is 180 runs from 5 VerSe CT templates, with a template that differs from the target. They are repeated conditions, not 180 patients.

## Slide 9: Experimental Setting: Each Control Rules Out One Explanation

Now the experiments.
We use the official Scoliosis1K split,
with 744 training sequences
and 749 test sequences.
The network and training length are always the same.
Our main metric is Macro F1.
It gives the three classes equal weight,
so a model cannot score well by ignoring the rare ones.

The table shows what each model adds to the real data.

Repeat real is the baseline.
It simply draws the rare real cases more often.

The lower three rows are the important controls.
They use the same 537 clips and the same labels.
Only the shift is different.

Zero warp does not move anything.
Sine warp uses an ideal, smooth curve.
HYB-02 uses the real X-ray curve.

So if HYB-02 beats zero warp, the shape matters.
If it beats sine warp, the real curve matters.

All of these models look at silhouettes.
We also tried body pose as the input.
We come back to that near the end.

One warning: we have seen the test scores several times,
so all of these comparisons are exploratory.

> **Q&A: Doesn't zero warp have wrong labels?**
> - Yes, on purpose. It takes a negative clip, keeps the neutral or positive label, and shifts nothing. Any gain over repeat real therefore cannot come from the spine shape.

## Slide 10: How Much of the Training Data Is Synthetic?

How much synthetic data do we really use?

On the left is what we store.
We use all 744 real training sequences
and add 537 synthetic ones.
That makes 42% synthetic in total.
For the negative class it is only 13%,
but for the two rare classes it is 75%.

On the right is what the model sees.
Each batch has 8 sequences,
and exactly one of them is synthetic.
It can come from any class,
so being synthetic says nothing about the label.

The classes are drawn at 1 to 1 to 2,
the same as in the baseline.

> **Q&A: Which models follow this rule?**
> - The synthetic bodies, zero warp, sine warp and HYB-02. The naive mix had 448 synthetic sequences, none of them negative, and no fixed number per batch.
> **Q&A: Is a batch 8 or 32?**
> - Each batch has 8 sequences with 4 clips of 30 frames each, so 32 clips. 4 of the 32 are synthetic.

## Slide 11: Naive Mixing Taught the Model to Spot Fakes

Our first attempt failed, and it shaped everything after it.

We simply mixed synthetic patients into the real data.
These tables count the test sequences.
Each row is the true class, each column is the prediction,
and a good model puts its counts on the diagonal.

Real data only is on the left, and the mixture is on the right.
Now everything is in the first column.
The model calls 748
of 749 sequences negative,
and Macro F1 drops to 14.4%.

Why? We looked at its own training set.
Every real sequence was called negative.
Every synthetic one was called neutral or positive.

So the model did not learn scoliosis.
It learned to spot fakes.
Only the rare classes had synthetic samples,
so "looks synthetic" became a shortcut for "patient".

> **Q&A: Did you add synthetic negatives?**
> - Yes (E7 in the report). Macro F1 was still only 16.1%. Both runs have one seed.

## Slide 12: Fully Synthetic Bodies Never Beat Repeating Real Data

Next, we used the batch rule from before,
with one synthetic sequence in every batch.
This removed the collapse.

But the scores are still low.
In this chart, each dot is one seed,
and the short bar is the average.

We tried three versions of the synthetic body.
The first uses the 2D curve, the second the 3D spine.
Both reach about 68%.
The third copies the body size, motion and image style
of the real training data, and it reaches 70.9%.
That one has only a single seed, so we cannot confirm the gain.

The dashed line is the baseline.
It only repeats real cases, and it reaches 82.2%.
So these synthetic bodies made things worse, not better.
By the goal in our proposal, the original plan failed.

One likely reason is that a simple classifier
can still tell synthetic from real every single time.

> **Q&A: Which codes does the report use?**
> - 2D-curve body is E9, 3D-spine body is E12, calibrated body is E14, and repeat real is E2.

## Slide 13: Keeping Real Gait Makes the Source Harder to Spot

That is why we moved to real gait.
Before training, we asked two questions about each data set.

This is how we get the percentages.
We take the model trained on real data only and keep it fixed.
It turns each clip into a list of numbers.
Then a simple classifier learns from some of the clips,
and we score it on the clips it has not seen.

The horizontal axis asks:
how easily can a classifier spot the synthetic clip?
Further left is better.

The vertical axis asks:
can we still tell the three curve classes apart?
Higher is better.

The synthetic bodies, in green, are at 100%, the worst place.
HYB-02, in red, moves left to 76.0%,
and its curve classes are clearer, at 52.4%.

The blue points also use real gait,
but with little or no warp.
Their curve classes are no better than guessing.

HYB-02 is not perfect.
Chance is 50%, so HYB-02 is still partly recognizable.
But it was our best candidate, so we trained with it.

> **Q&A: Which features are these?**
> - Both axes use frozen features of the real-data-only model (E1). The blue points are zero warp, a 2D warp and HYB-01, an earlier version with a smaller shift. With raw outline features, HYB-02 scores 59.8% for the source and 38.2% for the curve class. The two feature sets should not be mixed.

## Slide 14: Whole-Sequence Test: HYB-02 Wins in All Three Seeds

Here is the result with the standard test,
where the model looks at the whole sequence at once.

HYB-02 reaches a Macro F1 of 88.2%.
The baseline reaches 82.2%.
That is a gain of 5.95 points,
and it wins in all three seeds.

Its average is also above zero warp and sine warp.
So at this point the story looks very clean:
adding a shape helps, and adding a real shape helps more.

On the right is neutral recall, our weak spot from the start.
It rises from 59.8%
to 73.5%.

But look at the spread.
Depending on the seed, it is anywhere
from 66.7% to 80.2%.

If we had stopped here,
we would have told you that spine curves work.

## Slide 15: 30-Frame Test: the Advantage Is No Longer Clear

But we did not stop there,
and this is the most important slide of the talk.

You may ask: the standard test uses all frames,
so why test with 30 frames at all?

Because we noticed a mismatch.
In training, the model always sees 30 frames.
In the test, it takes the maximum over 300 frames.
With ten times more frames, that maximum can behave differently.
If the gain is real, it should hold in both tests.

So we tested again.
We split each sequence into ten clips of 30 frames
and averaged the ten scores.
The weights are exactly the same. Nothing was retrained.

Now look at the chart.
A point to the right of zero means HYB-02 is better.
Grey is the whole sequence, and red is the 30-frame test.

Against the baseline,
the gain shrinks from 5.95 to 1.91 points,
and the interval runs from about minus 7 to plus 11.
So we cannot confirm an advantage.

Against zero warp, it is more serious.
The mean is now slightly negative,
and not one seed is better.

This means we cannot say
that the spine shape is what helped.

It does not prove that HYB-02 is useless.
With three seeds, the interval is simply too wide.
But the clean story from the last slide is gone.

> **Q&A: Why is the interval so wide?**
> - It is a paired t interval over 3 seeds, so there are only 2 degrees of freedom. The seed differences against repeat real are −1.47, +5.67 and +1.54 points.
> **Q&A: Which test is the main one?**
> - The whole-sequence test stays the main one, because it was chosen first. We report both and never pick the better one for each model.

## Slide 16: Conclusion: Promising, but Not Yet Proven

So, three conclusions.

First, our original plan, fully synthetic bodies, did not help.
A classifier could always tell them from real people.

Second, warping real gait is promising.
With the standard test, it wins in every seed.

Third, we do not know the cause yet.
The advantage depends on how we test,
and we do not have enough evidence
that a real curve is better than a simple sine curve.

## Slide 17: Which Test Should We Trust?

That leaves an open question: which test should we trust?

On the left is the official test set.
With 30-frame clips, the silhouette models, in grey, go down.

The red lines are the other input we tried, body pose,
which means the positions of the joints.
These models go up.

Our first idea was that the type of input explains this.
But on the right, on our internal validation set,
the silhouette model also goes up.
So that explanation is not enough.

Both tests have a reason behind them.
The first is the standard one,
and the second matches the training.
But we should not simply choose the test we like,
because we have already seen the official scores.

Instead, we wrote down a decision rule before training.
We will finish HYB-02 on the validation data and follow that rule.

These results are provisional.
Some seeds are missing, and the validation set is small.

> **Q&A: What is missing?**
> - HYB-02 on the validation split is paused at about 2,700 of 12,000 steps. Seed 0 is missing for the pose models P0, P1, P4 and P6.
> **Q&A: Do pose models beat the baseline?**
> - No. All 13 weights gain 7 to 25 points with 30-frame clips, but every mean stays below repeat real.

## Slide 18: What These Results Cannot Show, and What Comes Next

Finally, the limits, each with a next step.

We have seen the test set many times,
so we need new data to confirm anything.

The split is by sequence, not by person,
so the next split should separate the subjects.

Three seeds are too few, above all for the 30-frame test,
so we need more runs.

We have not tested other class ratios,
so the planned comparison still has to be run.

We have no X-ray and gait from the same person,
so we cannot check whether a warped gait
looks like a real patient.
A real patient may also walk differently,
and our method only changes the shape.

And our synthetic labels use the Cobb angle,
which does not match the screening labels exactly.

The first step is to settle how to test.
Only then is it fair to compare synthetic data again.

## Slide 19: How AI Was Used in This Project

We used AI heavily in this project,
mainly Claude Code, Codex,
and Gemini inside Google Antigravity.

They wrote and revised code, ran jobs, computed statistics,
and drafted the report, these slides and this script.

We set the research question and the direction,
obtained the datasets, and managed the machines.

Our result charts are drawn from our own result files,
and no image generator was used.

Thank you. We are happy to take questions.

## Appendix (Slide 20): All 14 Configurations

(Backup slide. Use it if someone asks about another model.)

This table lists all 14 configurations, including the failed ones.
The code column gives the names used in the report.
Rows with one seed have no standard deviation.

## Appendix (Slide 21): Paired Differences Under Both Tests

(Backup slide. Use it if someone asks for the numbers per seed.)

These are the paired differences for each seed.

With the whole sequence, zero warp already beats the baseline.
So part of the gain does not need any spine shape.

> **Q&A: Is the p-value of 0.00077 still valid?**
> - It describes HYB-02 against repeat real over 3 seeds on the whole-sequence test. It is not corrected for multiple tests and does not cover the choice of test.

## Appendix (Slide 22): Pose Models Do Not Beat Silhouettes Yet

(Backup slide. Use it if someone asks about pose or fusion.)

All 13 pose and fused weights improve with 30-frame clips.
But every average is still below the silhouette baseline.

This table is provisional, because several seeds are missing.

## Appendix (Slide 23): Real Curves Vary More Than Sine Curves

(Backup slide. Use it if someone asks why we use real curves.)

Real curves bend in many different places.
Sine curves put the peak in almost the same place every time.

But this is only a difference in shape.
We have not confirmed that it improves screening.

## Appendix (Slide 24): HYB-02 Mainly Removes Missed Neutral Cases

(Backup slide. Use it if someone asks which errors change.)

With the whole-sequence test,
the share of neutral cases called negative
falls from 39.9% to 24.1%.

With 30-frame clips, we cannot confirm this advantage.
