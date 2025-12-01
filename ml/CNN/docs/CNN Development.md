---
tags:
  - CNN
---
# Overview


> [!Todo]
> - [x] Convert to HDF5 source (medium)
 >- [x] Figure out why tf we're not improving (HARD), see below and [Feb 14 Group meeting](../../../Feb%2014%20Group%20meeting.md)
> - [x] ~~Move from $\pi^{0}$ data to ALPs data (HDF5 incl.) MEDIUM~~
> - [ ] Annotate for hyper-parameter tuning MEDIUM




# Notes

## Iteration 1:
Goals:
- Pad the awk arr  with vectorized opp(FUTURE:Still working on not using a 2d for loop)
- 80-10-10 Training Validation Testing separation of data
- Get simple CNN working
Current model architecture:
- 2 conv layers
- No batch normalization
- Flattened data completely
Current features:
- Energy deposits (e)
- x pos
- y pos
- layer number
Above are the only things that we get with the real data.
Future feature implementations(?):
- particle momentum components
- Cell dimensions
- Layer energies (ECAL_e->HCAL_e)

We can use the global variables for the clusters as well, but in this setup it would be hard to implement because global variable implementation is just objectively harder in this architecture.

## Iteration 2
Performance seemed consistently poor on training and validation, and after some research I think it was under-fitting. I attempted to correct for that with a third convolutional layer but then I think I ended up overfitting and the performance degraded.

Used a technique called **dropout**, which just tosses a fraction of neurons each iteration.

Switched from SGD to Adam, which seemed to improve convergence. Why this worked so well I need to read up on the details but it seemed Adam kept track of the behavior of a feature thus far.

"Think of it like training a team where on any given day, some team members are randomly absent."

![[../../../../../../Supplemental Files/images/Pasted image 20250116075621.png]]

![[../../../../../../Supplemental Files/images/Pasted image 20250116075625.png]]

### Current Issues
- Preprocessing time is WAY too long, largely  because of the initial double for loop. I really need to modify that before working with larger datasets
- No current frame of reference on model performance, we converge on 92% and I'm not sure if I should pivot to generalizing or keep working on the small improve this current model.


> [!Todo] Current Requirements
> - [ ] Test with different energies with no tranining
> - [x] The error rate here feels too good, and I worry that I somehow trained on testing data
> - [x] Vectorize assignment operations, 🔺
> - [ ] Use lowered density energy to resize and see if that changes
> - [x] Add a README on how to plot this and how it works to run
> - [ ] Make a presentation about how the CNN works with images and all
> - [x] Group meeting tomorrow morning, I can keep working on it before the meetings

Testing with more data is a great way to put more work into it.
I can also test with 0:100 training testing to confirm there's no overlap

- [ ] #task Ask Dr. Andeen about the weekly meeting 9:00am-10:AM 🆔 Andeen Lab ⏳ 2025-01-17


I'm training on 10k events, so I *might be doing more overfitting* since the performance is like too good.

There's a good graph that people like to make which helps to see if overfitting.

I can make the loss function graph. If I go down and then go back up then it's a sign of being overtrained. It would be better to add more data.
New data which I can use, with diff energy levels and alps.
Read about **Loss curves** and how to use them to characterize
Lab's been doing 20 epochs so it might also be good to add
Push to the gitlab


There are also ways to parallelize for-loops, which we can use when there's no more option. Things like:
- Numbajit
- Clonar Analysis

Awkward arrays are a datatype designed by partphys people for part-physisicst. Built on vects and lists.
Let's you have lists of lists, at like a dictionary meeting a list with irregular sizes. **Columnar analysis**. Awkward arrays let you do that with weird shaped data.
This is also most of partphys

Also just general code sanitation overhaul, so that it's all in scripts.
Parameter optimization could also be interesting and I just run them in a batch at the same time.
- Esp with the larger
Dr. Andeen has a tutorial, Lauren is also sending some linked below:

Move from pi_0 to alps in the training data. I can see if that affects the performance too.
They're hoping to be done with this by early summer.
Files here (just test against these):
- `afs/cern.ch/user/l/llarson/eos/public/Merged_VLL/cell_level`
- When I need to work with them, I can use the terminal to make a copy to a local directory. To get there,
	1. I need to fix that double for loop
	2. Refactor the existing code to be in scripts, while I'm doing this I can also just tidy up
	3. Write a README


## Data Leakage Originally
I'd tried to figure out what caused the model to have such high performance originally, and I think it came down to how I binned the data. I hadn't separated it out before binning, and part of what that meant is I don't think I noticed when some of the test data then got preprocessed. It got a sense of the spacial distribution of the test data, letting it cheat.
https://cds.cern.ch/record/2824797/files/ATL-COM-PHYS-2022-718.pdf


## Iteration 3

Summary:
- The model still plateus at 53% accuracy and now I know why the different architectures are doing that
### Normalization Swapping
#### Layer-wise normalization results
```
Early stopping triggered
(research) (base) amer_@arm64-apple-darwin20 CNN % /Users/amer_/miniconda3/envs/research/bin/python "/Users/amer_/Documents/Obsidian Vault/Personal/Lab/Andeen Lab/calo-ml/analysis/CNN/prototype.py"
Processing pi0 data...
Processing gamma data...
Applying normalization...
Initializing model...
Using device: cpu
Epoch 1/20
Train Loss: 0.7034, Train Acc: 53.0%
Val Loss: 0.6921, Val Acc: 53.7%
Learning Rate: 0.001000

Epoch 2/20
Train Loss: 0.6987, Train Acc: 52.8%
Val Loss: 0.6910, Val Acc: 53.5%
Learning Rate: 0.001000

Epoch 3/20
Train Loss: 0.6972, Train Acc: 52.6%
Val Loss: 0.6930, Val Acc: 53.7%
Learning Rate: 0.001000

Epoch 4/20
Train Loss: 0.6953, Train Acc: 53.2%
Val Loss: 0.6913, Val Acc: 53.8%
Learning Rate: 0.001000

Epoch 5/20
Train Loss: 0.6955, Train Acc: 53.3%
Val Loss: 0.7070, Val Acc: 53.7%
Learning Rate: 0.001000

Epoch 6/20
Train Loss: 0.6942, Train Acc: 53.0%
Val Loss: 0.6919, Val Acc: 53.7%
Learning Rate: 0.001000

Epoch 7/20
Train Loss: 0.6923, Train Acc: 53.4%
Val Loss: 0.6905, Val Acc: 53.7%
Learning Rate: 0.000100

Epoch 8/20
Train Loss: 0.6914, Train Acc: 53.5%
Val Loss: 0.6902, Val Acc: 53.7%
Learning Rate: 0.000100

Epoch 9/20
Train Loss: 0.6921, Train Acc: 53.3%
Val Loss: 0.6911, Val Acc: 53.6%
Learning Rate: 0.000100

Epoch 10/20
Train Loss: 0.6919, Train Acc: 53.3%
Val Loss: 0.6901, Val Acc: 53.7%
Learning Rate: 0.000100

Epoch 11/20
Train Loss: 0.6920, Train Acc: 53.6%
Val Loss: 0.6916, Val Acc: 53.4%
Learning Rate: 0.000100

Epoch 12/20
Train Loss: 0.6912, Train Acc: 53.4%
Val Loss: 0.6913, Val Acc: 53.7%
Learning Rate: 0.000100

Epoch 13/20
Train Loss: 0.6920, Train Acc: 53.4%
Val Loss: 0.6902, Val Acc: 53.7%
Learning Rate: 0.000010

Epoch 14/20
Train Loss: 0.6916, Train Acc: 53.3%
Val Loss: 0.6902, Val Acc: 53.7%
Learning Rate: 0.000010

Epoch 15/20
Train Loss: 0.6914, Train Acc: 53.3%
Val Loss: 0.6903, Val Acc: 53.7%
Learning Rate: 0.000010

Early stopping triggered
```

#### Log normalization
```
Processing pi0 data...
Processing gamma data...
Applying normalization...
Initializing model...
Using device: cpu
Epoch 1/20
Train Loss: 0.7015, Train Acc: 52.7%
Val Loss: 0.6903, Val Acc: 53.8%
Learning Rate: 0.001000

Epoch 2/20
Train Loss: 0.6961, Train Acc: 53.1%
Val Loss: 0.6906, Val Acc: 53.9%
Learning Rate: 0.001000

Epoch 3/20
Train Loss: 0.6963, Train Acc: 52.8%
Val Loss: 0.6955, Val Acc: 53.7%
Learning Rate: 0.001000

Epoch 4/20
Train Loss: 0.6967, Train Acc: 53.2%
Val Loss: 0.6976, Val Acc: 53.6%
Learning Rate: 0.001000

Epoch 5/20
Train Loss: 0.6946, Train Acc: 53.3%
Val Loss: 0.6986, Val Acc: 53.5%
Learning Rate: 0.001000

Epoch 6/20
Train Loss: 0.6908, Train Acc: 53.6%
Val Loss: 0.6906, Val Acc: 54.1%
Learning Rate: 0.000100

Early stopping triggered
```

#### Global
```
Processing pi0 data...
Processing gamma data...
Applying normalization...
Initializing model...
Using device: cpu
Epoch 1/20
Train Loss: 0.7028, Train Acc: 52.0%
Val Loss: 0.6903, Val Acc: 54.8%
Learning Rate: 0.001000

Epoch 2/20
Train Loss: 0.6987, Train Acc: 52.6%
Val Loss: 0.6930, Val Acc: 54.9%
Learning Rate: 0.001000

Epoch 3/20
Train Loss: 0.6961, Train Acc: 52.4%
Val Loss: 0.6938, Val Acc: 54.9%
Learning Rate: 0.001000

Epoch 4/20
Train Loss: 0.6944, Train Acc: 52.9%
Val Loss: 0.6963, Val Acc: 45.3%
Learning Rate: 0.001000

Epoch 5/20
Train Loss: 0.6956, Train Acc: 52.8%
Val Loss: 0.6986, Val Acc: 54.6%
Learning Rate: 0.001000

Epoch 6/20
Train Loss: 0.6923, Train Acc: 53.2%
Val Loss: 0.6886, Val Acc: 55.1%
Learning Rate: 0.000100

Epoch 7/20
Train Loss: 0.6928, Train Acc: 52.8%
Val Loss: 0.6890, Val Acc: 54.9%
Learning Rate: 0.000100

Epoch 8/20
Train Loss: 0.6919, Train Acc: 53.3%
Val Loss: 0.6892, Val Acc: 55.0%
Learning Rate: 0.000100

Epoch 9/20
Train Loss: 0.6925, Train Acc: 53.1%
Val Loss: 0.6889, Val Acc: 55.1%
Learning Rate: 0.000100

Epoch 10/20
Train Loss: 0.6922, Train Acc: 53.1%
Val Loss: 0.6890, Val Acc: 54.9%
Learning Rate: 0.000100

Epoch 11/20
Train Loss: 0.6920, Train Acc: 53.1%
Val Loss: 0.6887, Val Acc: 55.1%
Learning Rate: 0.000010

Early stopping triggered
```




### Data Analysis
```
Class Distribution: {'class_counts': [9900, 8600], 'class_fractions': [0.5351351499557495, 0.4648648500442505]} Layer Statistics: photon statistics: Mean energy per layer: [20623.0390625, 37581.57421875, 320.6932067871094, 306.10076904296875, 9.698392868041992, 0.12662361562252045] Sparsity per layer: [0.9996119141578674, 0.9984930157661438, 0.9993300437927246, 0.9994968175888062, 0.9999626874923706, 0.9999995827674866] non_photon statistics: Mean energy per layer: [26805.986328125, 29901.87109375, 186.90452575683594, 188.20404052734375, 7.807442665100098, 0.07263314723968506] Sparsity per layer: [0.9995942711830139, 0.9985735416412354, 0.9994213581085205, 0.9995364546775818, 0.999967634677887, 0.9999994039535522] Layer Correlations: Layer 0 correlations: [0.9999998807907104, -0.003177083795890212, -0.007606362458318472, -0.007635192479938269, -0.0038443056400865316, -0.001186299603432417] Layer 1 correlations: [-0.0031770840287208557, 1.0, 0.1776348352432251, 0.07349734753370285, -0.004034155514091253, -0.0017221641028299928] Layer 2 correlations: [-0.007606362458318472, 0.1776348203420639, 1.0, 0.8284330368041992, 0.06877807527780533, -0.0009403146686963737] Layer 3 correlations: [-0.007635193411260843, 0.07349734753370285, 0.828433096408844, 1.0, 0.1416957676410675, 0.0002136936818715185] Layer 4 correlations: [-0.0038443056400865316, -0.004034155514091253, 0.06877807527780533, 0.1416957676410675, 1.0, 0.005834393668919802] Layer 5 correlations: [-0.001186299603432417, -0.001722163986414671, -0.0009403146686963737, 0.00021369369642343372, 0.005834393203258514, 1.0]
```


I did some basic data analysis on the
The data is over 99% empty space. The convolutions are probably unfairly reducing the signal as they pass through.


![](../../../../../../Supplemental%20Files/images/Pasted%20image%2020250213211050.png)

It makes sense that each layer is the most strongly correlated to the adjacent layers given how the collision information should work.

Plus, we're plateauing at 53% because in this dataset that's the ratio of photon to $\pi^{0}$ events
![](../../../../../../Supplemental%20Files/images/Pasted%20image%2020250213211242.png)

One informative part about the function of the data though, was the graph below

![](../../../../../../Supplemental%20Files/images/Pasted%20image%2020250213211326.png)
The photon count does increase in the second layer, which makes sense given how I know it's designed.
Essentially, I think the incredible sparsity is the reason my current techniques keep failing and I need to accommodate.
- https://ai.stackexchange.com/questions/7369/are-deep-learning-models-suitable-for-training-with-sparse-data
- Above seems to confirm the reason
- Here too: https://www.nature.com/articles/s41598-023-47437-6
- https://arxiv.org/pdf/1711.10275


Weekly update to Lauren

>I can type up my updates for the week here, I'd love to talk to you about it sooner than later cause I was having a lot of trouble getting the model to perform better than random chance. Below is a quick summary of what I did and what I think is going on!
>
>TLDR: Models aren't improving and staying at 53%, I'm not sure why. I suspect either the data is too sparse to work well with a CNN, or I'm missing a fundamental component. This ate up so much of my time that I wasn't able to annotate the methods for the hyperfine tuning later, or properly switch to hdf5. In hindsight I probably should have paced my time better. The code is on github, but is very poorly documented since I started throwing things at the wall to no avail. Notes are attached, the subheading is Iteration 3 for what I did this week (though it doesn't include information on the last model, since I haven't yet typed it up)
>
>1. Got lxplus all working so I can run models on it now and have been
>2. Implemented the new architecture I was talking about last week. This is where the troubles started. Just like the previous model, on first run it reached it's peak accuracy of 53%. The architecture was not considerably different from the last, but enough so that the issue pointed toward something I did wrong shared in the models. My first thought was that it was normalization, so I made a custom normalization class to see if different normalization techniques even marginally improved the model performance. It didn't. It was around this time that I implemented a braking system, where if the performance didn't improve I then tried implementing a resnet architecture (tried being key word here, it was my first time doing that). I had already read that resnet helps with models whose error rates increase with larger layer depth, so I was thinking that it was possible that the data was having trouble with even the two layers from my initial test bench model. Same performance.
 >
>3. Then I wrote some data analysis code since by that point I was worried that there was something more fundamental going on. The things I mainly checked from the data were:
 >
>4. The balance of the data
>5. Standard statistics on each layer (sparsity,standard deviation, mean, etc)
>6. I tried making some useful statistics on the weighted positions and the shower width, but those I was a bit shaky on
>7. Basic layer by layer correlation tests so I could check my preprocessing
>
>The results there that were most helpful, was that my preprocessing didn't change fundamental features about the data (adjacent layers were still correlated), energies were concentrated in the first two layers in a predictable fashion, and that the data was 99.9% sparse. The sparsity was what I currently think is causing the issue. My understanding of how convolutional networks is admittedly limited, but most of the work I've already done and references I've already used to understand it has been in the context of substantially more dense data. I'm suspicious that not accounting for this is causing a big problem, but I'm not sure how to reconcile it. The data might be so sparse and clustered that when the convolutions happen and then pooling, the signal gets drowned out by the noise. What I've done so far hasn't just shown marginal improvement, it's shown none. Also, the source of the 53% accuracy rate ended up just being the data's ratio of event-to-non-event. None of my models thus far break it within uncertainty. I attached the ROC of this model to the chat, I haven't actually plotted the ROC of the next model but the actual data suggests it's the same. I have my notes for what I did so far that I'll attach shortly as well, which include the graphs. After this I did two things,
>
>8. research dive, I wanted to see other examples of CNNs implemented on sparse data. An issue I saw consistently was that a lot of computational power was wasted, and in the papers I read through they also seemed to suggest sparse CNNs also performed better. The papers I read are also in the notes! Our case was different, but the data from the papers referred to sparse point projection data from MRI scans. I have more reading to do on this, I found a few libraries which might work but I'm not really sure how sparse convolutions operate and am still unsure if this is really my problem
>9. I went back to data analysis, to try and come up with a more informed technique. Everything that I did here was honestly just informed guessing so I'm totally open to any suggestions you have, it was what I hoped to discuss in the meeting. I ran some more thorough layer-by-layer spread calculations on the data. The spread in the initial layer was asymmetric, so I tried an asymmetric kernel. Midlayers because I wanted to capture more features in a single block I widened the kernel to a 5x5, then I figured later kernels didn't need that spread since there isn't much data so I went back down to a smaller kernel.
>
>Ontop of that I reduced the dropout from .3 to .1. Still no improvement. Not only that, the behavior was identical (random chance).
>
>Overall I'm just really stuck. I'm clearly reaching some fundamental issue but I'm not sure if it's me and how I inherently program, or something with the data. Any help you could give me would be _so_ appreciated. Especially near the end I was really unsure in the tricks I did to get this to work. My suspicion is that if it isn't me (which to be clear I'm not confident saying), then I'm not sure a CNN is a good fit for this dataset. The data is really sparse, and I think that's making it hard to extract features that aren't instantly drowned.
>
>Hope the move goes well!
^update

- Wait what if I process the data and *make* it dense? Like, I do a DFT. I need to non-localize my events. O lose efficiency, but I didnt need that. Would that work? I should read into this first, can it even learn if I obfuscate the features?
	- Shit how would I even make the classifier work? I'd need to undo the DFT at some point. Like the labels on the data get thrown completely out if I do a DFT, right?
- I could also work on scaling the data, back with the initial meeting Lauren mentioned there was another preprocessing method? If I do anything it's this first. I need to go back to basics


https://www.sciencedirect.com/science/article/pii/S1359431125000390

http://ecmlpkdd2017.ijs.si/papers/paperID11.pdf

Medical point cloud data thus far has been the most helpful cause it's both 3D, and sparse.

ELECTRO HW AND DISCRETE NOOO ~ 3hrs

***
## Iteration 4


- We expect better performance on $\pi^{0}$ than we do on the ALPS because $\pi^{0}$ data is more spread out and distinct
- Because there is examples of papers which at least perform decently, it's likely something going on with my preprocessing/ architecture over an **inherency** in the data
- https://www.sciencedirect.com/science/article/pii/S0168900219312999
- The goal of what I'm doing is to replicate previous studies before we go and say that we did a new thing.
- Switch over to the hdf5 style **first**, it has pre-normalized cell energies so I wouldn't need to worry about that.
- Thank **GOD** that it's not like a data issue
- The GNN has a YAML file it reads in and runs it all against, the fork is `11-gnn` inside the configs file.

### Memory and Performance Issues
I either run fast with all my data thrown into memory, or incredibly slow by running an IO operation each time I need to access the data. Originally I got the best balance taking 4 weeks to train. Some timing code showed the IO operation was constraining me, so I pre-calculated the grid information (only runs once each model initialization, saves time). Then I also pre-calculated the tensor information from the data into chunks. Larger chunks means les IO access and faster speed, but smaller means I can work with lower memory. I then can queue up chunks in memory. Right now for the gpu1 memory constraint (I trained with about 1gb of remaining memory)


```
Batch 11/49993, Loss: 0.7630, Avg batch: 0.575s, Data loading: 0.146s, Compute: 0.359s, Est. remaining: 478.7 min
Batch 21/49993, Loss: 0.5614, Avg batch: 0.433s, Data loading: 0.203s, Compute: 0.193s, Est. remaining: 360.5 min
Batch 31/49993, Loss: 0.9775, Avg batch: 0.402s, Data loading: 0.243s, Compute: 0.135s, Est. remaining: 335.1 min
Batch 41/49993, Loss: 0.8518, Avg batch: 0.366s, Data loading: 0.242s, Compute: 0.104s, Est. remaining: 304.4 min
Batch 51/49993, Loss: 0.6357, Avg batch: 0.362s, Data loading: 0.260s, Compute: 0.086s, Est. remaining: 300.9 min
Batch 61/49993, Loss: 0.5986, Avg batch: 0.348s, Data loading: 0.261s, Compute: 0.074s, Est. remaining: 289.4 min
Batch 71/49993, Loss: 0.6090, Avg batch: 0.346s, Data loadin
```

### Reading of Previous Paper

I'm not sure if this in particular made a difference from the initial arch since there were other issues I found later, but I implemented multiple streams for our layers (1-2 and 5-6 later combined). Then training for 12 epochs (stopped to analyze separate code behavior and over plateau of validation) yielded

![](hdf5Model/output/test_roc_curve.png)
Curve looks good and doesnt indicate anything bad, its where we expect to be!


![](../../../../../../Supplemental%20Files/images/Pasted%20image%2020250314090345.png)

![](hdf5Model/output/final_training_curves.png)

I can actually go and check that false negatives were because of the mass
- Future azal, they seem to have been!
layer 4,5,6 contain useful no information
- **Could be interesting to remove layers 5 and 6 and see if performance changes! Single photons do make it further**
- Can also go back and just use the single stream to see performance as well

If I want to play with hyperparam optimization, I can use the system called CONDOR. Lets me use and abuse cpu and gpu power,Its a bunch if digital servers where I can run the iterations at the same time.
Can set up a meeting with Gabe and example scripts on how to set this up.  Not rn cause he's on vacation

2 plots could be interesting, 1 for mass ranges

He takes a bunch of roc curves and splits them to different mass ranges. It would be interesting to see if I get better performance with versus worse mass ranges.
Mass is pre-given in the file. We have the ALPs decay to photons wi

Instead of testing inspeficic ranges
- Dont wanna do that, cause you need to quantify all dataset uncertainty. Two models, and two uncertainty is really over-complicated. I can just only make the ROC curve over the data in a given range
	- Basically only filter during the ROC curve calc

https://indico.cern.ch/event/1500377/contributions/6317300/attachments/3024622/5337739/20250303_peeking_transformer.pdf

I graph the alps and the $\gamma$ versus the CNN score
![](../../../../../../Supplemental%20Files/images/Pasted%20image%2020250314093721.png)

to see how the model is classifying them with different scores
- Just what value does the CNN end up giving you for a spefcific event
Write code for the two plots (ROC) and mass reconstruction first, since they're needed

Watch how the different match ranges affect the ROC curve and AUC

Lauren will be back Friday next week, but we can meet or not

- Remember to ask about lxplusgpu

https://atlas-software.docs.cern.ch/athena/gpu/

There's also the SWAN service (their jupyter service)

It's also totally cool to just message Lauren/Andeen and can just ask them about the usage and sharing in the main chat

If I can have my computing limit stuff to a script, I can write a guide
- Just like document and give examples of it

Put all this in slides (3-4) for Monday
- Base explanation, zero padding
- plots
- 2 new recommended plots

https://docs.google.com/presentation/d/1_1gyIwufyQLmgJTA0DuAtX8xFk04GOx6stnQS1Y04M8/edit#slide=id.p1

The above is the kickoff slides which summarizes where we currently are and I can reference that


Ran the model for 10 more epochs, and saw no significant performance improvements/

## Ignoring last 3 Layers

**Motivation**: In the analysis of the data, I saw the below trend

Layers 3,4,5 essentially have no energy in them. Lauren asked hwo removing them might impact performance given that they are ocmposed of such a weak signal. Located at `analysis/CNN/hdf5Model/multiStream Output All Layers/analysis/plots/layers/energy_heatmap_by_layer.png`. Also see `analysis/CNN/hdf5Model/multiStream Output All Layers/analysis/data/layer_correlations.csv` for direct correlation analysis.
- More analysis was in `analysis/CNN/hdf5Model/multiStream Output All Layers/analysis/data/`


To write the model which ignores the last few layers, to save like development time I'm just going to make those layers return zero so I don't need to re-preprocess or rewrite serious things and risk making too big of changes.


To remove the influence of those layers I just replaced them with the zero tensor, I need to check if that's a valid way to do that. I did that because I already spent the time pre-calculating the tensors of the entire dataset. While I could have recalculated them and then fixed the new model to match the shapes, it was just faster to slightly modify my existing model without those layers at all. This makes sense, since those layers are *actually* mostly zero. Replacing their result with a zero tensor would essentially do nothing. That's just with the multistream version of the model though. Anything else remains to be seen

## Iteration 5: Multiarch Testing

All models were trained for a target of 20 epochs (though some hit an early stopping trigger)
I ran the following models now with the known arch style
- Multi-stream all layers (MSAL)
- Multi-stream 3 layers (MS3L)
- Single-stream all layers (SSAL)
- Single-stream 3 layers (SS3L)
All those were put through the model's chunked training data. NOTE, while the first 3 models were run with a chunk size in the preprocessed tensors of 10,000 events,  SS3L was run with chunk size of 50,000. This was just because more memory was available with it's training.
The single stream models trained faster, but it's important to note that the GPU was under substantially less stress during their training.
A key point is that each model seemed to have the same ROC score across distributions, but it's actual confusion matrix and CNN score distribution was different.



> [!bug] Fix the scales when doing a cross comparison







- Note that for MSAL, the original training curves were lost because while I trained the model with more epochs on request. I need to improve my curve generation to retain the previous session's data


| ![[../../../../../../Supplemental Files/images/CNN Development 2025-04-24 16.19.17.excalidraw\|center]] |
| ------------------------------------------------------------------------------------------------------- |
| Score Distribution comparision                                                                          |

Distribution by mass, and distribution by ROC mass


| ![[../../../../../../Supplemental Files/images/CNN Development 2025-04-24 16.22.01.excalidraw\|center]] |
| ------------------------------------------------------------------------------------------------------- |
| Score distribution Comparison by Mass                                                                   |



### Group performance further analysis
I think in terms of more rigorous analysis I'd want to
- Test each model on an arbitrary amount of noise, and plot to see which does better
- Standardize confusion matrices
- Maybe look at the activation pattern? I'm not sure it'll be visually helpful but who knows
- Maybe ensemble testing, I know that mixture of experts is popular nowadays for LLMs

Below are the results:

Noise level is normally 40MeV

Put all the graphs into a presentation for group meeting, presenting on Monday

Put it together by Sunday and I can go over it with Lauren by then

Any graphical display on how I'm doing the inputs, I can work with the architecture file from before. Pictures work well. The yellow purple color graphs are hard to read but Gabe might have an example on it.
Gabe made a plot similar for the two peak thing that I'm seeing
![](../../../../../../Supplemental%20Files/images/Pasted%20image%2020250509114204.png)
A graph like this could be good

All the inputs to my architecture need to be controlled through a central YAMl file, it should be read in from a YAML file so I can easily change the architecture. This is regardless on if I do CONDOR
This does make it easier to do CONDOR jobs though, and helps me configure better

https://gitlab.cern.ch/lepton-jets/calo-ml/-/blob/15-transformer-hyperparameter-scans/condor/submit_condor.py?ref_type=heads

This makes way more sense actually thank god

https://gitlab.cern.ch/lepton-jets/calo-ml/-/tree/15-transformer-hyperparameter-scans/condor?ref_type=heads

I can also ask ChatGPT it does know how to run CONDOR

Run the YAML file locally, run a single CONDOR job submission to make sure that things work. Small stages. Then make copies of the YAML, run a few tests, then vary to see what the outcome is.

 CONDOR is also a great way to test the multiple noise configurations.

I can ask dev about the model sensitivity, but it goes beyond what we're working on rn.

We're gonna have new data beginning of June.

![[../../../../../../Supplemental Files/images/CNN Development 2025-05-11 23.38.36.excalidraw]]

Okay actually using the heatmap idea from Lauren and Gabe, I at least figured out why the noise accuracy and AuC graphs were different!
The AuC works off of relative score differences, while accuracy works off of the decision boundary. The MS models simply shot away from the contrasted region instantly!



Why though is still a mystery, but it seems like they are at least pulling from different features.

## Retraining on Gabe's second generation Data
I'm going to train my two highest performant models over 20 epochs (i might want to double training time), and see their results. No other code change.
SSAL AuC: .70
MS3L AuC

| Model | AuC | Epochs |
| ----- | --- | ------ |
| SSAL  | .71 | 20     |
| MS3L  | .70 | 20     |


![[../../../../../../Supplemental Files/images/CNN Development 2025-05-28 15.45.01.excalidraw]]
Above are the mass distributions for SSAL and MS3L. Their respective ROCs are .71 and .70 which are very poor. It seems like since the models are heavier on the lower masses, the features the CNN is recognizing over the larger mass range are just too subtle for lower masses.
We want a model which can handle all masses cumulatively.

> [!Tip] Is there a possible way to make an ensamble system, where I train custom models on each troublesome mass range, and then use a collection of their reports to classify? I wonder how that system would compare. I'd then use that system to blind label data again and see if it performs any differently



When gpu1 went down my extra training reset, but with Gabe's new data I was thinking of doubling the training time to see if there was a performance change. I was reading about some methods to better analyze CNN performance through interpreting activation layers, but was unsure about it so TBD

SSAL does seem to be using the same features though, because look at the mass shape
![[../../../../../../Supplemental Files/images/CNN Development 2025-05-28 15.48.12.excalidraw]]
Both instances of the SSAL on their loser mass range, have a splitting in their first mode. Plus even with the larger mass range, the ratio of when classification is actually good is about the same. That's so interesting.


### ROC Data on old models
Just as a sanity check, I might check the RoC performance of the old models on the new data and just see how they look

I'd want the RoC, and then the mass distributions. I'd want to save everything to new folders
To do that I need to run cnnScoreDistribution, and rocCurveAnalysis on both models for the training data and have that saved to folders. I probably want to add command line options to specify the models, which means it might be faster to make a wrapper file for this.
For rocCurveAnalysis it'll be faster to just manually change the filename

Okay I just changed filenames it *was* faster. By the looks of it, I'm not getting much meaningful insight. The ROC is shit(max .6 for SS, .68 for MS), that's basically all this gives me. It does seem to suggest that MS is grabbing some feature that SS isn't since it's generalizing better.
For now, that's what is going to support my claim that **the MS models generalize better.**
MS3L
**Overall AUC = 0.57**

| Bin | Mass Range (GeV)  | ALPs Count | AUC   |
| --- | ----------------- | ---------- | ----- |
| 1   | -0.0000 to 0.0431 | 10517      | 0.533 |
| 2   | 0.0431 to 0.0750  | 10516      | 0.535 |
| 3   | 0.0750 to 0.1200  | 10517      | 0.535 |
| 4   | 0.1200 to 0.2000  | 10516      | 0.536 |
| 5   | 0.2000 to 0.3126  | 10517      | 0.541 |
| 6   | 0.3126 to 0.4863  | 10516      | 0.549 |
| 7   | 0.4863 to 1.4662  | 10517      | 0.607 |
| 8   | 1.4662 to 2.5000  | 10517      | 0.688 |
SSAL
**Overall AUC = 0.52**

| Bin | Mass Range (GeV)  | ALPs Count | AUC   |
| --- | ----------------- | ---------- | ----- |
| 1   | -0.0000 to 0.0431 | 10517      | 0.494 |
| 2   | 0.0431 to 0.0750  | 10516      | 0.496 |
| 3   | 0.0750 to 0.1200  | 10517      | 0.498 |
| 4   | 0.1200 to 0.2000  | 10516      | 0.498 |
| 5   | 0.2000 to 0.3126  | 10517      | 0.499 |
| 6   | 0.3126 to 0.4863  | 10516      | 0.513 |
| 7   | 0.4863 to 1.4662  | 10517      | 0.546 |
| 8   | 1.4662 to 2.5000  | 10517      | .606  |
**the features learned from center-only collisions don't transfer to anywhere-on-surface collisions**.

### Possible other steps
If I want to pursue the router method, to see if it has water I first need to train specialist networks concurrent to each other. Than ontop of that I need to train a router network. If those all work out I'll flush out the meat.
(214) 755-1142

0- MS3L
1- SSAL
2- SS3L
3- MSAL


| tmux session number | Model | Epochs | Time Per | Est Total | Completion |
| ------------------- | ----- | ------ | -------- | --------- | ---------- |
| 0                   | MS3L  | 30     | 20       | 10hrs     | ~8am       |
| 1                   | SSAL  | 30     | 17       | 10hrs     | ~8am       |
| 2                   | SS3L  | 30     |          |           | ~9am       |
| 3                   | MSAL  | 30     | 20       |           | ~9am       |
|                     |       |        |          |           |            |


## Gabe New Data

First I need to be on lxplus regardless since gpu1 is down
lxplus preprocess command

| Item  | Dir                                                                                         |
| ----- | ------------------------------------------------------------------------------------------- |
| TEST  | /eos/user/g/gpinheir/calo_sim/calo-ml/samples/hdf5s/alp_gamma_50_300_GeV_merged_2M_TEST.h5  |
| TRAIN | /eos/user/g/gpinheir/calo_sim/calo-ml/samples/hdf5s/alp_gamma_50_300_GeV_merged_2M_TRAIN.h5 |
| VAL   | /eos/user/g/gpinheir/calo_sim/calo-ml/samples/hdf5s/alp_gamma_50_300_GeV_merged_2M_VAL.h5   |


```
 python preprocess.py --out-dir $ALP_DATA_PATH/sparseCalc --chunk-size 10000 --val "/eos/user/g/gpinheir/calo_sim/calo-ml/samples/hdf5s/alp_gamma_50_300_GeV_merged_2M_VAL.h5" --test "/eos/user/g/gpinheir/calo_sim/calo-ml/samples/hdf5s/alp_gamma_50_300_GeV_merged_2M_TEST.h5" --train "/eos/user/g/gpinheir/calo_sim/calo-ml/samples/hdf5s/alp_gamma_50_300_GeV_merged_2M_TRAIN.h5"
```

![](../../../../../../Supplemental%20Files/images/Pasted%20image%2020250530000655.png)
*Seen above is MS3L trained on the new Gabe Data, early stopping was triggered after 12 epochs*.

Testing Gabe's smearing hypothesis: If the particles are in motion, then maybe the showers themselfes when binned just lose that critical information.
>The lower masses for sure will impact the performance, but I don't understand why it would perform worse than just a DNN on the cells. We should check the preprocessing you are doing and make sure that it makes sense given that these new samples the position of the shower is "smeared" because we move the particle gun around
>If I had to guess that's probably where the performance is suffering. Though maybe because for the CNN we have to "re-bin" the data, it's smearing the shower and making it more difficult to classify

To do this, I first wanted to personally visualize the binning and see if an increased binning resolution did in fact help.

![](../../../../../../Supplemental%20Files/images/Pasted%20image%2020250530000754.png)
![](../../../../../../Supplemental%20Files/images/Pasted%20image%2020250530000759.png)
It seems like it does! The ALP is clearly smeared, and the smearing isn't obvious with the lower binning. Note that I selected a random ALP high mass event to visualize above so that my human eye could distinguish the differences.

After confirming this was worth training time, I wrote some code to allow me to toggle early stopping off (it was a bit of a pain when I'm not on a time crunch).

On top of that, I modified all the files to do with the grid sizing to now be 32.

Steps to train are
1. New preprocessing of the tensors
2. Run training! early stopping off, epochs 20
I'm gonna run this training on the SSAL to hopefully get it in by group meeting.

```
python preprocess.py --out-dir $ALP_DATA_PATH/spConv/preprocessed --chunk-size 10000 --val "/eos/user/g/gpinheir/calo_sim/calo-ml/samples/hdf5s/alp_gamma_50_300_GeV_merged_2M_VAL.h5" --test "/eos/user/g/gpinheir/calo_sim/calo-ml/samples/hdf5s/alp_gamma_50_300_GeV_merged_2M_TEST.h5" --train "/eos/user/g/gpinheir/calo_sim/calo-ml/samples/hdf5s/alp_gamma_50_300_GeV_merged_2M_TRAIN.h5" --grid-size 64
```

Training command
```
python trainingMain.py --early-stopping False --epochs 20 --model SpConv_SS3L
```

 Avg batch: 0.034

## Condor

Find repo with condor data
Outline what i need to go
GOAL: Submit at least one job by today

1. Download Gabe's data to UChicago (Shower)
	- Woudl it be faster to pull directly without preprocesing agian
	- `rsync -avz azamer@lxplus.cern.ch:/eos/user/a/azamer/data/ALP_HDF5/preprocessed/ /data/azamer/ALP_HDF5/preprocessed`
	- It was actually going to be much slower, which revealed a pretty big issue anyway with sparse tensors, so i just switched to those
	- This is saving to `$ALP_DATA_PATH/sparseCalc`, so i need to move it down to` ./preprocessed`, and set the ALP_DATA_PATH system variable to point that directory
2. Setup conda env (Shower)
3. Write out jobs
4.
$G4CWTYgbqjsCdb
```
systemctl --user start tmux.service
```

[Lauren May 30th](../../../Lauren%20May%2030th.md)
lxplus912.cern.ch

912

```
python trainingMain.py --early-stopping False --epochs 10 --model SSAL --continue-training --lr .0001
```

```
python spconv_preprocessing.py --input metadata.json --output-dir spconv_cache/
```


### Investigating this insane thing
![](../../../../../../Supplemental%20Files/images/Pasted%20image%2020250602173535.png)
Like hello? Why is performance like this??
i'm gonna try this
>Make a visualizer to be able to pull events based on mass and location with the position graph to see a random event in that region.

That way I can at least see how the shape behavior is changing
I want 2 side by side 2D histograms, based on how I generated these two graphs
![](../../../../../../Supplemental%20Files/images/Pasted%20image%2020250602173852.png)

![](../../../../../../Supplemental%20Files/images/Pasted%20image%2020250602173930.png)
Graph on left is frequency histogram with y binning based on the obvious symmetry. Y is the y value, x axis is the mass range, the z axis is the frequency of that bin at that mass.
On the right it's from that y binning sliced AUC plot, Y axis is y, x is mass, z is the AuC


```
# %% Create side-by-side 2D histograms (UPDATED)
import matplotlib as mpl
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

# Left plot: Frequency histogram
im1 = ax1.imshow(frequency_grid, origin='lower', cmap='viridis',
                 extent=[mass_edges[0], mass_edges[-1], y_edges[0], y_edges[-1]],
                 aspect='auto', norm=mpl.colors.LogNorm())

ax1.set_xlabel('ALP Mass (GeV)', fontsize=12)
ax1.set_ylabel('Y Position (Layer 2)', fontsize=12)
ax1.set_title('Event Frequency by Y Position vs Mass', fontsize=14)
ax1.grid(True, alpha=0.3)
cbar1 = plt.colorbar(im1, ax=ax1)
cbar1.set_label('Number of Events', fontsize=12)

# Middle plot: Average CNN Score
im2 = ax2.imshow(cnn_score_grid, origin='lower', cmap='plasma', vmin=0, vmax=1,
                 extent=[mass_edges[0], mass_edges[-1], y_edges[0], y_edges[-1]],
                 aspect='auto')

ax2.set_xlabel('ALP Mass (GeV)', fontsize=12)
ax2.set_ylabel('Y Position (Layer 2)', fontsize=12)
ax2.set_title('Average CNN Score by Y Position vs Mass', fontsize=14)
ax2.grid(True, alpha=0.3)
cbar2 = plt.colorbar(im2, ax=ax2)
cbar2.set_label('Average CNN Score', fontsize=12)



ax3.set_xlabel('ALP Mass (GeV)', fontsize=12)
ax3.set_ylabel('Y Position (Layer 2)', fontsize=12)
ax3.set_title('Class Purity (Fraction of ALPs) by Y Position vs Mass', fontsize=14)
ax3.grid(True, alpha=0.3)
cbar3 = plt.colorbar(im3, ax=ax3)
cbar3.set_label('Fraction ALPs (Label 1)', fontsize=12)

plt.tight_layout()
plt.show()

```

## Sparse Convolutions with new features
That previous insane spacial distribution thing made me think the model was suffering from generalizing against spacial invariance, something common with CNNs.
To test that, I made `cell_x,cell_y` the binned 2D features, and the baryonic centers extra features like energy.

Lauren message below:
>
Hi Lauren! Sorry for the radio silence the past week, I was sick over the weekend and then I got too caught up with work. Major updates over the past week and a half were that I did a detour to speed up model training time since iterating was getting too difficult, so I implemented the sparse convolution system I talked about a few months back and halved the training time on the new data (~20ish hours to ~9). I only figured out how to convert the SSAL and SS3L models and their preprocessing systems. Preprocessing with this system is a bit different in execution, but should be the same theme as before. It's just that with the sparse tensors, I save a binned coordinate (using the same binning style as before, and inheriting it's problems) along with the energy. I only save the non-zero bins and convolve them.
>
> Theoretically the sparse convolution model should perform identically to the original convolutions. The change was more for me to be able to work faster. The perk is that it _seems_ like I should scale better to computing new features. To test, I trained the new Sp_SS*L models on the same features as their non-sparse architectures and got identical performance with about 9 hours of training.
>
> Also as a sidenote, before I trained the same way as the original data, I tried using 3D convolutions over using layers, and performance suffered to .68 AuC. That made sense though since each layer has different properties
>
> After all of that, I finally did what I mentioned I would do and made new tensors incorporating the global positioning data. The x and y were used as the actual cell information in the tensors, and then the barycenter values (not binned) were added as features similar to energy
>
> AuC was about .72, but I actually need to recalculate it since my old evaluation functions dont work on the new architecture
>
> In that vein, do you have a suggestion on how to best like, manage switching architectures at this scale? I've been putting off refactoring to make switching between training types for different archs better since it would be confusing and time consuming
>
> There were a few more things I know I did do, but I never wrote them down and was too fever'd to properly remember so if I send more updates and they seem out of timeline, it's cause I remembered sorry
>
>
>
> **TLDR, 2x speedup on SS*L models, tested new features to improve varying spacial performance, need to do some refactoring to send in updated results!**
>

Below are comparisons against SSAL and Sp_SS3L
![[../../../../../../Supplemental Files/images/CNN Development 2025-06-15 18.03.11.excalidraw]]

The mass ROC's
![[../../../../../../Supplemental Files/images/CNN Development 2025-06-15 18.04.19.excalidraw]]


Okay, what if I keep doing everything I've done here, revert to 32x32 binning, and force the model to *also* classify mass. Then it has to learn mass based features right?

https://medium.com/gumgum-tech/multi-task-learning-what-is-it-how-does-it-work-and-why-does-it-work-294769c457bb
>That is, rather than have a single _decision function_, or way of interpreting the hidden layers output, you have two, each trained on a specific task. This would encourage the hidden layers to find patterns that are more generally useful for both tasks. In other words, we would be training a model that focuses on generally positive or negative language, rather than language focused on restaurants or movies or uninteresting idiosyncrasies of either dataset. This would create a more robust model, one better at avoiding the common pitfalls of over-fitting and that better generalizes to new data.
MAYBE?


```
python preprocess.py --out-dir $ALP_DATA_PATH/multiTask/preprocessed --chunk-size 10000 --val "/eos/user/g/gpinheir/calo_sim/calo-ml/samples/hdf5s/alp_gamma_50_300_GeV_merged_2M_VAL.h5" --test "/eos/user/g/gpinheir/calo_sim/calo-ml/samples/hdf5s/alp_gamma_50_300_GeV_merged_2M_TEST.h5" --train "/eos/user/g/gpinheir/calo_sim/calo-ml/samples/hdf5s/alp_gamma_50_300_GeV_merged_2M_TRAIN.h5" --batch-size 10000 --grid-size 64

```



For the group meeting, Mini-Lar is a simulation, ATLAS is also refined simulated data?
- Why are we using $\pi^{0}$s
- The DNN needed like 50 epochs, why?
Took only samples within the same compared ranges
I think something happened but i cant understand whats happening cause i just got whooshed
Multitask is looking pretty good! 10 epochs in and we're already outperforming by .01
I do need to tweak the loss function though when I get around to hyperparam tuning.

![](../../../../../../Supplemental%20Files/images/Pasted%20image%2020250616094951.png)

![](../../../../../../Supplemental%20Files/images/Pasted%20image%2020250616102651.png)



```
python preprocess.py --out-dir $ALP_DATA_PATH/multiTask/preprocessed --chunk-size 10000 --val "/eos/user/g/gpinheir/calo_sim/calo-ml/samples/hdf5s/alp_gamma_50_300_GeV_merged_2M_VAL.h5" --test "/eos/user/g/gpinheir/calo_sim/calo-ml/samples/hdf5s/alp_gamma_50_300_GeV_merged_2M_TEST.h5" --train "/eos/user/g/gpinheir/calo_sim/calo-ml/samples/hdf5s/alp_gamma_50_300_GeV_merged_2M_TRAIN.h5" --batch-size 10000 --grid-size 64 --norm max_cell

python trainingMain.py --no-early-stopping --epochs 20 --model SpConv_SS3L  --batch-size 32
```


Okay i think we're really pushing the low mass barrier now
![[../../../../../../Supplemental Files/images/CNN Development 2025-06-17 00.37.27.excalidraw]]


```
python layer_diagnostics.py \
    --h5-path "/eos/user/g/gpinheir/calo_sim/calo-ml/samples/hdf5s/alp_gamma_50_300_GeV_merged_2M_VAL.h5" \
    --spconv-metadata $ALP_DATA_PATH/multiTask/preprocessed/test_data_metadata_spconv.json \
    --n-events 100
```


Accidentally crushed the spacial shape dumped all layer enegies ot the first layer. I now have the energy at each layer given a voxel as a feature.

For a prelim test I dropped to 32x32 binning (also cause forgot flag)

>Just with straight adding in the layer energy features back and no other changes, the model is performing substantially worse (AuC .64). I'm not completely sure what caused the drop but I'm running my older tests to check. My best guess is that the energies are more sparse now that they're better distributed?

I'm pulling back up to 64x64 to confirm that the only change was breaking out the layer energies. Since all I was doing was simply summing them, I'm not sure why things should be performing worse now?
- **Is it the weighted barycenter energies?** Well when I removed the barycenter feature entirely, it should have been better.
940 session 7


Well now the model is clearly overfitting, training and validation loss are diverging.
For now I'm setting $\beta=0$ so I can only focus on the first head.
According to [this](https://medium.com/geekculture/how-does-batch-size-impact-your-model-learning-2dd34d9fb1fa), my large batch sizes might be a *really* bad idea

Test Loss: 0.6380
Test Accuracy: 60.51%
ROC AUC: 0.6628

Final Test Results:
Accuracy: 60.51%
ROC AUC: 0.6628

Something is up, and i dont know how to identify it.

Latest trainigng overnight
- batch size 32
- grid size 64
- $\alpha=1$,$\beta = 0$
- Normalization `max_cell`. DIFFERENT THAN CLUSTER


Make a series of plots of the data so I cam compare

XYZ, color plot of the particles so I can see that I know what's going on. Make sure it looks correct, print stats that look like the data
- original
- preprocessed
- Fed in tensors
- directly compare the events, give them IDs or something
——

- Make sure I'm matching the labels right

Try training on the old non-smeared data and see if my performance remains the same. Then I can see if I'm somehow changing the max_e_cell basis.
- Just like, do it today cause it seems very doable

Pytorch tensorflow library called Zapp. It does feature importances, toolkits for looking into a blackbox of the algo.
- I can use this to go back and look into it

Yeah I can just go back and start from scratch

Could try making the model smaller, and dfop the last layer


- .79 to .78
```
python preprocess.py --out-dir $ALP_DATA_PATH/multiTask/preprocessed --chunk-size 10000 --val "/eos/user/g/gpinheir/calo_sim/calo-ml/samples/hdf5s/alp_gamma_50_300_GeV_merged_2M_VAL.h5" --test "/eos/user/g/gpinheir/calo_sim/calo-ml/samples/hdf5s/alp_gamma_50_300_GeV_merged_2M_TEST.h5" --train "/eos/user/g/gpinheir/calo_sim/calo-ml/samples/hdf5s/alp_gamma_50_300_GeV_merged_2M_TRAIN.h5" --batch-size 10000 --grid-size 64 --norm max_cell

python trainingMain.py --no-early-stopping --epochs 20 --model SpConv_SS3L  --batch-size 32
```
session 2

okay so like, training on the barycenter raw features was bad

Maybe the model is too simple?
There's a paper which she might have sent me by ben Nackman

[Batch size 128](https://pdf.sciencedirectassets.com/271580/1-s2.0-S0168900219X00340/1-s2.0-S0168900219312999/main.pdf?X-Amz-Security-Token=IQoJb3JpZ2luX2VjEMf%2F%2F%2F%2F%2F%2F%2F%2F%2F%2FwEaCXVzLWVhc3QtMSJIMEYCIQDIRV8ast0pij0HSYW1Aer1UUdpzswXp2WidhlmTZjgQwIhALWgN61PfNbYIjxhu%2FjzlxP0RwExSZMvr08TZXzye9PXKrsFCMD%2F%2F%2F%2F%2F%2F%2F%2F%2F%2FwEQBRoMMDU5MDAzNTQ2ODY1Igx1dcVhmILyIOX6TRYqjwWEwfpUh4rTELSvRXuToiwK7r4H0HJBOp1533f%2BEb%2FOhweshvxKe99WTfr8tH%2BHTCsIc4xYST8lNiDOvK8Xnhh5VTmCe1iz%2BkAc9CAZVyVQbaoirKXXDcZ0XRg22s%2FkrL5W6mMKWSLkuQAEhGqAM32meuWcG6TdjPSBZ4Xd%2BbcyiE33UwpizxMQ7IzIR1ByObXVBEY4KUqtbRyDkAOffd2uVlD%2BqWPfvAHvX8%2B%2B7g7ygpzSHRmCXenZsq1iXZPTXxolxdM7nZZ4A7SHNDjUeLDR4x3KLjP0tM5aAy0qGt5NNP6DtkK5OVBguLJ9EBV6zWTF6GkecF%2Fe0Po5X9iMM5rAqE1G8ErrsiipmUIDWLkLxDzi5UARE41PjlHmQexeYkE6bCJ1vdWGmvGawpApXldCcrr8tzM8RSI7PalCszZHmeUeYMcx4WPiiXd7a5sGjw8Xgw2ql2h1yGDoPYxKBUcclvM1wK8jGUwBqzjWzNLN9EmC%2FBayrOgrFfXB2%2FldVGXTdXI0ImMkYzOXJAfrxycC4nfkauiuBZUy4oAgKrZJ71%2ByUJ%2F1bqrZBIcWVVHd273mqxfTU6Da5ir%2BB30hr0ULbIpzQjN2eUjGVd0toUUtELLf%2FmjY4LI%2FfSLaH00EsYFTIiJqbneSLOzACmL9uk4OA5fFzoRoijNTK1QwUOSGSOYUIHTwxItIdEph%2FLzZDe31LBcX8TJh02MBj%2BIp6%2Bes%2ByojcbmOkAiGE4Hl%2BQ0WAklXmXZf%2BiozM3t16%2Bb5zA0M9YgqwzDFWchMeMCdG7WyxVYlWnh9Rjy5EPyd5GpbTE%2F2Qci3%2Bb8vB2liTNYtZbsMuXLBC8cU%2Fajr%2FXdWoQ7%2BKoChWIdp03wqqarNNmFSMNjGisMGOrABf0LfzyfPMeTIU7ipjAdWfU%2Fu7boYmR%2FYhH1LMn9m0QQh4BosKxy%2FwFUvq9IG4ZsYLOTWqO%2FAa1zSGFc0y0mPFHTHJ5NRoXadphW9jzuyOrYJJbbqPl44zXISYHojnuhrxkEtXS7OwwQqXybX%2B58PaPbPJkedodkjp8P1lgUG9%2BLxu%2BZe%2F2pmyzLpAose9ySdwv96SGXutkEGWbwwC7%2BcP%2FyveP62dM9piur4tIdpFXc%3D&X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Date=20250630T155008Z&X-Amz-SignedHeaders=host&X-Amz-Expires=300&X-Amz-Credential=ASIAQ3PHCVTY3OOBRWWT%2F20250630%2Fus-east-1%2Fs3%2Faws4_request&X-Amz-Signature=524403ad1d4349d8b2d4f4ffeae0da643418046c178dc3fba9806f5b62d73874&hash=2e969d44422f965eca0e911a0171da696fac67bf5bcbee4d8f0c4f44770096f1&host=68042c943591013ac2b2430a89b270f6af2c76d8dfd086a07176afe7c76c2c61&pii=S0168900219312999&tid=spdf-8c8d67a6-772d-4ad2-b536-3f5fdc4341b7&sid=b823646a38c5404a1358a833c5f85c698c1egxrqa&type=client&tsoh=d3d3LnNjaWVuY2VkaXJlY3QuY29t&rh=d3d3LnNjaWVuY2VkaXJlY3QuY29t&ua=171c5f565102035451&rr=957ed14c1a231455&cc=us)
Could try making the model bigger to see that things work
They need to be pushing this to publication soon, so like aiming for winter. Me and the transformer
See if I can improve things by the hyperparameters, then focus on making the repo ready on gitlab/github.
Go through how her DNN is setup with her readme, because I should be able to run her DNN the same way she runs her DNN.

Finish up the CNN on hyperparams, then make the repo publishable.

Work on hyper-parameter optimization for next week.
In terms of time line, im not hugely involved with writing the paper (same as her), starting in the fall it would be pretty reasonable to start working on the Athena and root things with the real data
Inconsistent starting July.



/eos/user/a/azamer/data/ALP_HDF5/multiTask/preprocessed

Goal to get the paper ready for publication by the end of August
upload what the current code that I have to gitlab and make it so that she has instructions to follow so she can run it, and then convert it to the YAML system to validate working it. I can work through this over the weekend, this is just an audit.
Push what I have today so she can present on so that she has access to everything, along with making sure it's refactored.


Make tensors, how normalizing them
To make the tensors, it's the zero binning system we described

XY as coordinates, $e_{1}$,$e_{2}$,$e_{3}$, bary_x(cell distance), bary_y (cell distance)
![[../../../../../../Supplemental Files/images/CNN Development 2025-07-17 10.07.03.excalidraw]]
https://github.com/facebookresearch/SparseConvNet - Send her the visual of how it's working
- **This isn't the library I am using, but it's the same source paper**
Been using cluster norm


The way her YAMl works is she tells it what she wants it to do, and it has a script called like `test` which just takes all the important model information inside the YAML. What would be good to have a writeup of the different tests I've done, architectures, how it affected the loss function if i did end up overtraining. Just clean up the documentation for how this ended up training.
Then also like upload what the working form of the code works, then we can both present the current status of the CNN at the Monday meeting. Just push like right after the meeting

Move my pretrained models to a public directory on lxplus, along with the tensor files. I can just directly share Lauren on these
Share the environment with her.
Send her the directory uchicago environment (make it public through command-line).
Send her everything on UChicago.
In lxplus do it through the command-line too
There is not a quicker way to do it than rsync :(
- I mean there's SCP

Aerosolized nicotine alarm clock

Share environment on both, files of preprocessed tensors on both, preprocessed models, and all the code, that way she can run it herself.
She'll be in contact over Mattermost on how she goes ad if she finishes and all that.
Make it so she can run it as soon as possible.
x


```
python cnn_train.py \
      --model SpConv_SS3L_3D \
      --dataset rawCords3D \
      --batch-size 256 \
      --epochs 50 \
      --learning-rate 0.001 \
      --optimizer Adam \
      --alpha 1.0 \
      --beta 0.3 \
      --job-id 3d_baseline

```

902

## CONDOR Hyperparameter Sweep

### Overview
Submitted 12 hyperparameter configurations for optimization on UChicago CONDOR:

**Parameter Space:**
- **Learning Rate Sweep**: 0.0005, 0.001, 0.002, 0.005 (4 configs)
- **Multi-task Beta**: 0.1, 0.2, 0.5, 1.0, 2.0 (5 configs) 
- **Optimizer Comparison**: Adam vs AdamW (2 configs)
- **3D Architecture**: SpConv_SS3L_3D baseline (1 config)

**Base Config:** SpConv_SS3L, 256 batch size, 30 epochs, α=1.0

### Results Status
Initial sweep (cluster 1395954) failed due to import errors - CONDOR submission fixed for proper directory transfer. Results will be saved in  with formatted JSON metrics, training curves, and model weights.

**Target Performance:** AUC > 0.75, Accuracy > 70%

## CONDOR Hyperparameter Sweep

### Overview
Submitted 12 hyperparameter configurations for optimization on UChicago CONDOR:

**Parameter Space:**
- **Learning Rate Sweep**: 0.0005, 0.001, 0.002, 0.005 (4 configs)
- **Multi-task Beta**: 0.1, 0.2, 0.5, 1.0, 2.0 (5 configs) 
- **Optimizer Comparison**: Adam vs AdamW (2 configs)
- **3D Architecture**: SpConv_SS3L_3D baseline (1 config)

**Base Config:** SpConv_SS3L, 256 batch size, 30 epochs, alpha=1.0

### Results Status
Initial sweep (cluster 1395954) failed due to import errors - CONDOR submission fixed for proper directory transfer. Results will be saved in output directories with formatted JSON metrics, training curves, and model weights.

**Target Performance:** AUC > 0.75, Accuracy > 70%
