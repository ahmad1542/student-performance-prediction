To run the project do these steps in order:
1- Install Python 3.10 or newer.
2- Open a terminal inside this folder.
3- Install packages: "python -m pip install -r requirements.txt"
4- Run: "python main.py"

Then two files and two folders will be produced first two files are the proccessed files inside data folders, a folder that have the warehouse and the last folder will contain the results.

What the columns mean
`ID`: anonymized student identifier (never used as an input to the model).
`ST.1` through `ST.7`: change in **semester GPA category** from one semester to the next: `1` means improvement, `0` means no category change, `-1` means decline.
`GGPA`: actual *graduation GPA category*, the label we wish to predict. A: 90–100; B: 80–under 90; C: 70–under 80; D: 65–under 70. The original research also defines E for below 65, but the supplied graduating-student training/testing sets have no E records.

## Five steps in `main.py`
1. **Preprocessing:** read, check, validate, and export the supplied category-change data. Original numerical semester GPAs are not provided, so the initial conversion of raw grades into -1/0/1 is taken from the published research, not performed here.
2. **Warehouse:** store cleaned records in SQLite, with one cohort dimension, one student-performance fact table, and a modeling view. This is a small educational analytical warehouse, not a full-scale enterprise data warehouse.
3. **Training:** train one Decision Tree using 31 students from the 2016 cohort.
4. **Testing:** predict the categories of 36 students from the 2015 cohort, compare them with actual values, and calculate accuracy. Also calculate a simple baseline that always predicts the most common training category.
5. **Visualization:** save a Decision Tree diagram and confusion matrix.

## Important interpretation
The dataset is extremely small, and the classes are imbalanced. Accuracy may be low. The purpose is to demonstrate a reproducible data-mining workflow, not to claim a reliable real-world academic predictor. Comparing results to the cited study is meaningful only when the same training/testing cohorts and similar model settings are used.

## Report and source
`Project_Report.docx` is an editable report with placeholders for your names, course and instructor. Do not submit with placeholders unchanged. The CSV records come from the 2023 research paper by Mallak et al., *Using Markov Chains and Data Mining Techniques to Predict Students’ Academic Performance*, Information Sciences Letters 12(9), 2073–2083, DOI: 10.18576/isl/120914.
