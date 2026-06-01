
from datasets import load_dataset

print("Testing connection to HuggingFace...")

try:
    print("\nDownloading CounselChat...")
    counsel = load_dataset("nbertagnolli/counsel-chat")
    print(f"CounselChat: {counsel}")
    print("CounselChat download SUCCESS")
except Exception as e:
    print(f"CounselChat FAILED: {e}")

try:
    print("\nDownloading ESConv...")
    esconv = load_dataset("thu-coai/esconv")
    print(f"ESConv: {esconv}")
    print("ESConv download SUCCESS")
except Exception as e:
    print(f"ESConv FAILED: {e}")

print("\nDone. Check results above.")