import shutil
import sys
model = sys.argv[1]
print('delete:', model)
if 'gpt2-large' not in model:
    shutil.rmtree(model)
