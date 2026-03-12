# Flight Delay Prediction ML Pipeline

A machine learning pipeline for predicting flight arrival delays using historical flight data.

## Features

- **Data Processing**: Automated data loading, validation, and preprocessing
- **Feature Engineering**: Advanced feature engineering with scikit-learn encoders (TargetEncoder, OneHotEncoder)
- **Temporal Data Splitting**: Year-based train/validation/test splitting
- **Multiple Models**: Support for RandomForest, XGBoost, and LightGBM
- **Hyperparameter Tuning**: Automated hyperparameter optimization with cross-validation
- **Model Persistence**: MLflow integration for model tracking and reuse
- **CLI Interface**: Command-line interface for easy pipeline execution

## Getting Started

### Prerequisites

- Python 3.8+

### Installation

Recommended: create and use a virtual environment before installing packages.

Windows (PowerShell)

```powershell
# Create venv and install
.\n+scripts\setup_env.ps1
```

macOS / Linux (bash)

```bash
# Create venv and install
bash scripts/setup_env.sh
```

Or manually:

```bash
# Create a virtual environment
python -m venv .venv
source .venv/bin/activate  # or .\.venv\Scripts\Activate.ps1 on Windows PowerShell

# Upgrade pip and install requirements
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Usage

### Command-Line Interface

The pipeline can be run using the CLI with various options:

```bash
# Run with default configuration
python -m src.cli

# Train only specific models
python -m src.cli --models random_forest xgboost

# Override training and test years
python -m src.cli --train-years 2019 2020 --test-years 2023

# Force retrain all models (ignore existing saved models)
python -m src.cli --force-retrain

# Use custom configuration file
python -m src.cli --config configs/custom_config.yaml

# Disable hyperparameter tuning
python -m src.cli --no-tuning

# Set logging level
python -m src.cli --log-level DEBUG
```

### CLI Options

- `--config`: Path to configuration YAML file (default: `configs/default_config.yaml`)
- `--models`: Models to train (choices: `random_forest`, `xgboost`, `lightgbm`)
- `--train-years`: Training years (space-separated integers)
- `--test-years`: Test years (space-separated integers)
- `--val-years`: Validation years (optional, defaults to year after last train year)
- `--force-retrain`: Force retraining even if saved models exist
- `--no-tuning`: Disable hyperparameter tuning
- `--log-level`: Logging level (choices: `DEBUG`, `INFO`, `WARNING`, `ERROR`)

### Configuration

The pipeline uses YAML configuration files. See `configs/default_config.yaml` for an example:

```yaml
data:
  data_dir: "data/Flights_20"

training:
  train_years: [2019]
  val_years: [2022]
  test_years: [2023]
  models_to_train:
    - "random_forest"
    - "xgboost"
    - "lightgbm"
  hyperparameter_tuning: true
  n_cv_folds: 5
  n_tuning_iterations: 50

mlflow_tracking_uri: "mlruns"
random_seed: 42
```

CLI parameters override configuration file values.

## Add your files

- [ ] [Create](https://docs.gitlab.com/ee/user/project/repository/web_editor.html#create-a-file) or [upload](https://docs.gitlab.com/ee/user/project/repository/web_editor.html#upload-a-file) files
- [ ] [Add files using the command line](https://docs.gitlab.com/topics/git/add_files/#add-files-to-a-git-repository) or push an existing Git repository with the following command:

```
cd existing_repo
git remote add origin https://lsogit.fzi.de/cazzonelli/online-arrival-prediction.git
git branch -M main
git push -uf origin main
```

## Integrate with your tools

- [ ] [Set up project integrations](https://lsogit.fzi.de/cazzonelli/online-arrival-prediction/-/settings/integrations)

## Collaborate with your team

- [ ] [Invite team members and collaborators](https://docs.gitlab.com/ee/user/project/members/)
- [ ] [Create a new merge request](https://docs.gitlab.com/ee/user/project/merge_requests/creating_merge_requests.html)
- [ ] [Automatically close issues from merge requests](https://docs.gitlab.com/ee/user/project/issues/managing_issues.html#closing-issues-automatically)
- [ ] [Enable merge request approvals](https://docs.gitlab.com/ee/user/project/merge_requests/approvals/)
- [ ] [Set auto-merge](https://docs.gitlab.com/user/project/merge_requests/auto_merge/)

## Test and Deploy

Use the built-in continuous integration in GitLab.

- [ ] [Get started with GitLab CI/CD](https://docs.gitlab.com/ee/ci/quick_start/)
- [ ] [Analyze your code for known vulnerabilities with Static Application Security Testing (SAST)](https://docs.gitlab.com/ee/user/application_security/sast/)
- [ ] [Deploy to Kubernetes, Amazon EC2, or Amazon ECS using Auto Deploy](https://docs.gitlab.com/ee/topics/autodevops/requirements.html)
- [ ] [Use pull-based deployments for improved Kubernetes management](https://docs.gitlab.com/ee/user/clusters/agent/)
- [ ] [Set up protected environments](https://docs.gitlab.com/ee/ci/environments/protected_environments.html)

***

# Editing this README

When you're ready to make this README your own, just edit this file and use the handy template below (or feel free to structure it however you want - this is just a starting point!). Thanks to [makeareadme.com](https://www.makeareadme.com/) for this template.

## Suggestions for a good README

Every project is different, so consider which of these sections apply to yours. The sections used in the template are suggestions for most open source projects. Also keep in mind that while a README can be too long and detailed, too long is better than too short. If you think your README is too long, consider utilizing another form of documentation rather than cutting out information.

## Name
Choose a self-explaining name for your project.

## Description
Let people know what your project can do specifically. Provide context and add a link to any reference visitors might be unfamiliar with. A list of Features or a Background subsection can also be added here. If there are alternatives to your project, this is a good place to list differentiating factors.

## Badges
On some READMEs, you may see small images that convey metadata, such as whether or not all the tests are passing for the project. You can use Shields to add some to your README. Many services also have instructions for adding a badge.

## Visuals
Depending on what you are making, it can be a good idea to include screenshots or even a video (you'll frequently see GIFs rather than actual videos). Tools like ttygif can help, but check out Asciinema for a more sophisticated method.

## Installation
Within a particular ecosystem, there may be a common way of installing things, such as using Yarn, NuGet, or Homebrew. However, consider the possibility that whoever is reading your README is a novice and would like more guidance. Listing specific steps helps remove ambiguity and gets people to using your project as quickly as possible. If it only runs in a specific context like a particular programming language version or operating system or has dependencies that have to be installed manually, also add a Requirements subsection.

## Usage
Use examples liberally, and show the expected output if you can. It's helpful to have inline the smallest example of usage that you can demonstrate, while providing links to more sophisticated examples if they are too long to reasonably include in the README.

## Support
Tell people where they can go to for help. It can be any combination of an issue tracker, a chat room, an email address, etc.

## Roadmap
If you have ideas for releases in the future, it is a good idea to list them in the README.

## Contributing
State if you are open to contributions and what your requirements are for accepting them.

For people who want to make changes to your project, it's helpful to have some documentation on how to get started. Perhaps there is a script that they should run or some environment variables that they need to set. Make these steps explicit. These instructions could also be useful to your future self.

You can also document commands to lint the code or run tests. These steps help to ensure high code quality and reduce the likelihood that the changes inadvertently break something. Having instructions for running tests is especially helpful if it requires external setup, such as starting a Selenium server for testing in a browser.

## Authors and acknowledgment
Show your appreciation to those who have contributed to the project.

## License
For open source projects, say how it is licensed.

## Project status
If you have run out of energy or time for your project, put a note at the top of the README saying that development has slowed down or stopped completely. Someone may choose to fork your project or volunteer to step in as a maintainer or owner, allowing your project to keep going. You can also make an explicit request for maintainers.
