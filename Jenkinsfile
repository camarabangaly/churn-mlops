pipeline {
    agent any

    environment {
        MLFLOW_TRACKING_URI = 'http://localhost:5000'
    }

    stages {
        stage('Install') {
            steps {
                sh '/home/etudiant/.local/bin/python3.12 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt'
            }
        }

        stage('Test code') {
            steps {
                sh '. .venv/bin/activate && pytest -v'
            }
        }

        stage('Validate data') {
            steps {
                sh '. .venv/bin/activate && dvc pull data/raw.csv.dvc && python -m src.validate_data'
            }
        }

        stage('Train') {
            steps {
                sh '. .venv/bin/activate && python -m src.train'
            }
        }

        stage('Quality gate') {
            steps {
                sh '. .venv/bin/activate && python -m src.quality_gate'
            }
        }
    }

    post {
        always {
            archiveArtifacts artifacts: 'metrics/*', allowEmptyArchive: true
        }
    }
}
