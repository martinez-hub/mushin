A resume reused cells whose task had moved, or whose file had a new name, in cases where the code no longer computes the same. 0.23.3 began to compare such cells, and its notes promised more than it did. The cells now run again, once, where:

- **A module holds more than what counted in the script it came from.** An import runs the whole file, so a line run only for its effect (`random.seed(1)`, a model registered by hand) counts there. Neither that line nor a later edit to it was seen, also where `study.py` became `lib/study.py` or a program now imports the script.
- **A script became a module, or the reverse, and it runs another project file that holds code.** What a script does to another module (`import my_models`, which registers the models) it does in the driver alone, and a module in each worker process, so under `joblib` or SLURM the two can give different results.
- **A file that the moved code used was emptied, dropped or added**, such as a package's `__init__.py`; or the package has a new name, was edited, and is run with `python -m`.
- **The main block of a renamed script changes what the task reads.**

Code that is only renamed keeps its cells, as before; but where the project files in use change with the rename, as when the program drops an `import` in the same step, they now run again once. The resilience guide lists the moves that a resume still does not notice. Cells that 0.23.3 reused wrongly keep their old record, so they run again at the next resume.
