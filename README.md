# Calo-ML

Repository for machine learning in low-level calorimeter data.

## Getting started

To get started

* First clone the repo with `git clone https://gitlab.cern.ch/lepton-jets/calo-ml.git`
* Create/activate the conda environment (see [lepton-jets environment](#conda))
* Install the [pre-commit](https://pre-commit.com/) hooks
* Create an aptly named branch `git checkout -b dev_<YOUR_NAME>` or `-b feature_name` (or better, a [git issue](#git)) and start developing!

### Conda lepton-jets environment <a name="conda"></a>
To run the calo-ml code, you will need the packages listed in the `environment.yml` file.
You can install them easily via conda by running

```
conda env create -p /path/to/environment -f environment.yml
```

It's best to create the environment with a path as above in a shared directory so other users can also use it.

### Linting and pre-commit
To ensure developers follow the same conventions, we use ruff and pre-commit to format and lint any code getting committed to this repo.
Both of these packages are included with the conda environment, but you can also install them locally with

```
pip install ruff
pip install pre-commit
```

In either case, for pre-commit to work you need to first install it

```
pre-commit install
```

You only need to do this once.
`pre-commit` will check that your code passes all of its checks every time you run `git commit`.
If anything doesn't pass the checks, it will format the offending code __but not commit anything__.
You will then need to re-run `git add` on the changed files before running `git commit` again.

If you would rather run all the checks and formatting before attempting to commit, you can do `pre-commit run` to run over all of your currently staged files, or do `pre-commit run --all-files` to run over everything.
Then when you run `git commit` everything should already be formatted and ready to go.

You can read more on how pre-commit works in [this post](https://stackoverflow.com/at/71270196).

### Pre-processing from ROOT to HDF5
The machine learning algorithms all take HDF5 files as their inputs, so we first pre-process the ROOT files produced from the signal generation to be in the right `.h5` format. The pre-processing scripts are under the `./preprocess` folder, where

```
h5_process.py :
    Converts input ROOT files into an HDF5 file. The user supplies a signal and background file and a maximum number of cells to store (currently set to 200), and then the processing script will save all the shower shape variables under the "jets" category in the .h5, and the cells under "consts". Trimming is done to remove any showers that return NaN for any of the shower shape variables. Signal inputs are stored with a label of 1, while background with a label of 0. The user also provide the output file name/path of the .h5

train_test_val.py :
    Takes in a pre-processed .h5 and makes train/test/val splits to be used for the machine learning models. This file also creates the "norm_dict.yaml" and "class_dict.yaml" files needed for on-the-fly normalization in the SALT framework. The current split ratio is 0.8/0.1/0.1 and the user supplied the input .h5 as well as the output prefix for the output .h5s and .yaml files.
    

utils.py :
    Contains various utility functions for the HDF5 files, for reading in the ROOT files, and zero-padding awkward arrays.
```

To run the pre-processing,

```
python -m preprocess.h5_process -s path/to/signal/file.root -b path/to/background/file.root -o output.h5
```

followed by

```
python -m preprocess.train_test_val -i path/to/file.h5 -o your_out_prefix
```

for the train/test/val split. Here the `-m` is important to make sure the imports work correctly!

### IMPORTANT: How To Develop/A User's Guide <a name="howto"></a>

* Modularize as much as possible! If your function is more than ~20-30 lines, it should likely be modularized (eg. make a smaller function for any repeated code or stand-alone operations).
* Use [type hints](https://docs.python.org/3/library/typing.html) and comment your code for legibility (a good example is the [numpy docs](https://numpydoc.readthedocs.io/en/latest/format.html)).
* IPython is incredibly useful when developing in the command line. You can run it with `python -m IPython` and import functions you are developing. You can update these functions mid-development with `%autoreload` (see [autoreload](https://ipython.org/ipython-doc/3/config/extensions/autoreload.html) to test your changes somewhat like a Jupyter notebook.
* `ipdb` is an excellent Python debugger that can also open up an interactive IPython session in the middle of your code, so you can print out values of variables, try new lines of code, etc. Add the line `ipdb.set_trace()` wherever you want to do this.

#### Useful Git Commands <a name="git"></a>

Git is a tool for version control and software storage.
The repository is stored online (the remote) as well as locally on your development computer.
As you are developing your local code, "committing" allows you to save and track changes made only by you.
"Pulling" (eg. updating your local code with changes in the remote) and "pushing" (sharing your local changes with the remote) allow your local machine to interact with the online repository.
The default online repository is called the "origin" and the default branch is `master`.

The development flow should be as follows:
* If there is a feature you'd like to add to the code, open up a [git issue](https://docs.gitlab.com/ee/user/project/issues/) and create a feature branch matching the issue
* Work on your branch until the feature is implemented. **Commit frequently** and give descriptive commit messages! Eg. `git add MYFILENAME.py` for changes to save, and `git commit -m "Added new plot X, fixed bug in Y, clean up and reformatting"`
* Create a [merge request](https://docs.gitlab.com/ee/user/project/merge_requests/) (MR) into `master`, review your changes thoroughly, and [request review](https://docs.gitlab.com/ee/user/project/merge_requests/reviews/) from someone else (it's always best if more than one person is looking at your code!). **For approvers**, you can and should [leave comments](https://docs.gitlab.com/ee/user/discussions/) on a merge request if something is not clear
* Merge your code once approved

Other notes
* Make a ["tag"](https://gitlab.cern.ch/feb2/feb2-analysis/-/tags) of master whenever the code is at a stable point (for example, after a LAr Week presentation or summary of results).
* **Pull and merge master** whenever you open a shell, or when you hear of useful changes. `git pull`; `git merge origin master`
    * On your first push to remote... `git push -u origin <YOUR_BRANCH>`
    * If you see "CONFLICT" and `Automatic merge failed; fix conflicts and then commit the result.`, it means that Git couldn't decide whether to save the remote or local code. Open the conflicted files and search for `HEAD`: you will find both versions in line, and you can modify the text file to pick which code should remain. Do a `git add` and `git commit` to resolve conflicts upstream.
* You can use the website interface to create MRs or use the [GitLab CLI](https://docs.gitlab.com/ee/editor_extensions/gitlab_cli/)
* You can share small pieces of code or ideas with others via [GitLab Snippets](https://docs.gitlab.com/ee/user/snippets.html)
