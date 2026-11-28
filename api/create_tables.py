from api.database import Base, engine
from api.models import Analysis, Patient


def create_tables():
    Base.metadata.create_all(bind=engine)
    print("NeuroGuard PostgreSQL tables created successfully.")


if __name__ == "__main__":
    create_tables()