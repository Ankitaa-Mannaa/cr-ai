# reset_namespace.py
from app.config import index

# change this if you want to reset a different user
USER_ID = 1
ns = f"user_{USER_ID}"

print(f"Deleting all vectors in namespace: {ns}")
index.delete(delete_all=True, namespace=ns)
print("Done.")
