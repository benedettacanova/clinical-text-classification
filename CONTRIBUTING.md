# Contributing to Medical NLP Text Classification Project

Thank you for your interest in contributing! We welcome any contributions that improve this project.

---

## How to Contribute

1. **Fork the repository**  
   Create a personal copy of the repo by forking it on GitHub.

2. **Clone your fork**  

   ```bash
   git clone https://github.com/your-username/your-repo.git
   cd your-repo
   ```

3. **Create a new branch**  

   ```bash
   git checkout -b feature/your-feature-name
   ```

4. **Make your changes**  
   * Implement your feature or bug fix.
   * Follow existing coding style and conventions.
   * Add comments and documentation where necessary.
   * Write clear and concise commit messages.

5. **Test your changes**  
   Before submitting your changes, run the test suite and the example pipelines:

   ```bash
   pip install -r requirements.txt pytest
   pytest -q
   ```

   The CI on GitHub runs the same checks plus a smoke run of both pipelines
   on the synthetic example data.

6. **Commit and push your changes**  

   ```bash
   git add .
   git commit -m "Brief description of your changes"
   git push origin feature/your-feature-name
   ```

7. **Open a Pull Request (PR)**  
   Go to your fork on GitHub and open a Pull Request against the main repository’s default branch.  
   In the PR description, please provide:
   * What you changed
   * Why the change is necessary
   * Any additional information or context

---

## A note on data and model artifacts

Never commit clinical data or anything derived from it. This includes the
`.pkl` artifacts produced by the pipelines: they embed the vocabulary fitted
on protected clinical text. The `.gitignore` blocks them by design.

---

## Code Style
* Follow PEP8 guidelines for Python code.
* Use meaningful variable and function names.
* Keep functions and methods focused and concise.
* Document your code with comments where needed.

---

## Reporting Issues
If you encounter bugs or have feature requests, please open an issue on GitHub with a clear description of the problem or suggestion.

---

## Getting Help
If you need assistance or have questions, feel free to open an issue or contact the maintainers.

Thank you for contributing and helping improve this project!
