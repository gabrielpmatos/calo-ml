---
tags:
  - CNN
---
# Overview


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
> - [ ] The error rate here feels too good, and I worry that I somehow trained on testing data
> - [ ] Vectorize assignment operations, 🔺
> - [ ] Use lowered density energy to resize and see if that changes
> - [ ] Add a README on how to plot this and how it works to run
> - [ ] Make a presentation about how the CNN works with images and all
> - [ ] Group meeting tomorrow morning, I can keep working on it before the meetings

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
-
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
