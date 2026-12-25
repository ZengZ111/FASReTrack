"""Frozen P0/P1 text copied from the completed offline S3 runner."""
import hashlib
SYSTEM = 'Does the description match the image?'
PROMPTS = {'P0': 'Question: Does the person in this candidate image match the target description?', 'P1': 'Question: Does the person in this candidate image match the target description? Focus on visible appearance, clothing, and activity. Use the evidence in the image, not assumptions.'}
def prompt(desc,version):return 'Target description: '+desc.strip()+'\n'+PROMPTS[version]+'\nReply with exactly one word: Yes or No. Do not describe the image and do not repeat the target description.'
def prompt_hash(version):
    return hashlib.sha256((SYSTEM+'\n'+prompt('{description}',version)).encode('utf-8')).hexdigest()

def replace_original_prompt(original, version):
    # Accept only the frozen original candidate-verification contract.
    prefix = 'Target description: '
    suffix = '\n'+PROMPTS['P0']+'\nReply with exactly one word: Yes or No. Do not describe the image and do not repeat the target description.'
    if not isinstance(original,str) or not original.startswith(prefix) or not original.endswith(suffix):
        raise RuntimeError('Unexpected input to candidate verifier; not the frozen P0 contract')
    desc=original[len(prefix):-len(suffix)]
    if original != prompt(desc,'P0'):
        raise RuntimeError('Original prompt does not match offline P0 template')
    return prompt(desc,version)

def verify_prompt_profile(profile, version):
    if profile.get('e2e_prompt_id') != version or profile.get('e2e_prompt_sha256') != prompt_hash(version):
        raise RuntimeError('Unexpected cloud prompt: start the matching tagged P0/P1 backend')
