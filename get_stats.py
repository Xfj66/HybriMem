import json
import glob

# 1. 读取所有的结果文件
files = glob.glob("/root/autodl-tmp/results_04gpt/evaluation_ultimate/sample_conv-*.json")

total_prompt = 0
total_completion = 0
total_tokens = 0
total_api_calls = 0

# 2. 遍历累加
for f in files:
    with open(f, 'r', encoding='utf-8') as file:
        data = json.load(file)
        stats = data.get('token_stats', {})
        total_prompt += stats.get('total_prompt_tokens', 0)
        total_completion += stats.get('total_completion_tokens', 0)
        total_tokens += stats.get('total_tokens', 0)
        total_api_calls += stats.get('api_calls', 0)

# 3. 计算平均值
avg_prompt = total_prompt / total_api_calls if total_api_calls > 0 else 0
avg_comp = total_completion / total_api_calls if total_api_calls > 0 else 0
avg_total = total_tokens / total_api_calls if total_api_calls > 0 else 0

# 4. 严格按照你的表格格式输出结果
print("=" * 40)
print("📊 论文填表数据一键生成 (改进 1+2+3)")
print("=" * 40)
print(f"Total prompt tokens (k) :  {total_prompt / 1000:.2f}")
print(f"Total completion Tokens (k):  {total_completion / 1000:.2f}")
print(f"Avg prompt tokens per call :  {avg_prompt:.2f}")
print(f"Avg completion tokens per call:  {avg_comp:.2f}")
print(f"Avg total tokens per call  :  {avg_total:.2f}")
print(f"Total Tokens (k)           :  {total_tokens / 1000:.2f}")
print(f"API Calls                  :  {total_api_calls}")
print("=" * 40)