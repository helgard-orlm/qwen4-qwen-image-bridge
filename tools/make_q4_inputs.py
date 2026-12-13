import sys, torch
T = ('<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n'
     '<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n')
for s in sys.argv[1:]:
    r = torch.load(f'q3_{s}.pt', weights_only=False)
    with open(f'q4in_{s}.txt', 'w') as f:
        for x in r:
            f.write(T.format(x['prompt']).replace('\\', '\\\\').replace('\n', '\\n') + '\n')
    print(s, len(r))
