# Calo-ML

Repository for machine learning in low-level calorimeter data.

## Getting started

To get started

* First clone the repo with `git glone https://gitlab.cern.ch/lepton-jets/calo-ml.git`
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
