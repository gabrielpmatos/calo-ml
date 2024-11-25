
## To Run:

To get started: best to run on lxplus or UChicago

* Run on lxplus or UChicago
* Create/activate the conda environment (see [lepton-jets environment](#conda))
* Install the [pre-commit](https://pre-commit.com/) hooks
* Create an aptly named branch `git checkout -b dev_<YOUR_NAME>` or `-b feature_name` (or better, a [git issue](#git)) and start developing!

1. run rectangular_cuts.cxx
2. run read_xml.py
3. run plot_cuts.cxx


## To run rectangular_cuts.cxx:

```
setupATLAS
lsetup "root 6.32.06-x86_64-el9-gcc13-opt" 
make
./rectangular_cuts
```

Curently to change the files run over you need to open the file and change the `inputbackground` and `inputsignal` variables, but we should change this 

This outputs a file called `TMVA_cut.root1`

## To run read_xml.py:

'''
python read_xml.py
'''

expects a file `/mydataloader/weights/TMVAnalysis_CutsGA.weights.xml`
creates the file `cuts_table.txt`

## to run plot_cuts.cxx
