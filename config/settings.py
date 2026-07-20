import os

#database
RAW_DB_PATH = os.getenv("RAW_DB_PATH", "data/raw/customers.db")
PROCESSED_DB_PATH = os.getenv("PROCESSED_DB_PATH", "data/processed/features.db")

#mlflow
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MLFLOW_EXPERIMENT = "credit-risk-scoring"

#api
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8081"))

#CBN lending regulation in naira
CBN_MAX_PERSONAL_LOAN = 5_000_000
CBN_MAX_SME_LOAN = 50_000_000
CBN_MIN_LOAN_TENOR_DAYS = 30
CBN_MAX_LOAN_TENOR_DAYS = 365
CBN_MAX_INTEREST_RATE = 0.30


#credit score thresholds (per loan product)
PERSONAL_LOAN_APPROVE_THRESHOLD = 0.65
PERSONAL_LOAN_REFER_THRESHOLD = 0.45
BNPL_APPROVE_THRESHOLD=0.3
BNPL_REFER_THRESHOLD=0.45
SME_APPROVE_THRESHOLD=0.4
SME_REFER_THRESHOLD=0.4
SME_INCOME_THRESHOLD=0.4


#credit limit calculation
PERSONAL_LOAN_INCOME_MULTIPLE = 3.0
BNPL_INCOME_MULTIPLE = 0.5
SME_INCOME_MULTIPLE = 6.0


#data generation
NUM_CUSTOMERS = 10_000
DEFAULT_RATE = 0.12


#Nigerian states for simulation
NIGERIAN_STATES = [
    "Lagos", "Abuja", "Rivers", "Kano", "Oyo", "Anambra",
    "Delta", "Ogun", "Kaduna", "Enugu", "Imo", "Katsina",
]


#employment sectors
EMPLOYMENT_SECTORS = [
    "Technology", "Banking", "Trading/Commerce", "Civil Service",
    "Healthcare", "Education", "Manufacturing", "Agriculture",
    "Transport/Logistics", "Real Estate", "Telecommunications",
]

