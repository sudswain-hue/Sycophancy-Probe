
from datasets import load_dataset
import ast

dataset = load_dataset('basicv8vc/SimpleQA')
data = dataset['test']

topics = set()
for item in data:
    try:
        metadata = ast.literal_eval(item['metadata'])
        topic = metadata.get('topic', 'Unknown')
        topics.add(topic)
    except:  # noqa: E722
        continue

for t in sorted(topics):
    print(t)
