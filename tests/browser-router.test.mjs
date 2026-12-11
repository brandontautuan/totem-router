import assert from 'node:assert/strict';
import test from 'node:test';
import {eligibleCandidates, route} from '../deploy/huggingface/router.mjs';

const candidate = {id: 'fr', name: 'Translator', capabilities: ['French']};
const ready = {...candidate, id: 'ready', runtime: {availability: 'ready', provider: 'local'}};
const unavailable = {...candidate, id: 'off', runtime: {availability: 'unavailable'}};
const task = {kind: 'specialist', task: 'Translate to French'};

test('ready agents have priority and unavailable agents are excluded', () => {
  assert.deepEqual(eligibleCandidates([candidate, unavailable, ready]), [ready]);
  assert.deepEqual(eligibleCandidates([candidate, unavailable]), [candidate]);
  assert.throws(() => eligibleCandidates([candidate, candidate]), /unique/);
});

test('an unavailable roster abstains before loading model files', async () => {
  const result = await route({...task, candidates: [unavailable]}, assert.fail, assert.fail);
  assert.equal(result.agentId, null);
});

test('model scores are restricted to an eligible agent or abstention', async () => {
  const generate = async (messages, settings) => {
    assert.match(messages.at(-1).content, /Translator/);
    assert.doesNotMatch(messages.at(-1).content, /Offline/);
    const values = {data: Float32Array.from([0, 8, 999, 2])};
    settings.logits_processor[0]([], values);
    assert.deepEqual([...values.data], [-Infinity, 8, -Infinity, 2]);
    return [{generated_text: [{role: 'assistant', content: 'A'}]}];
  };
  generate.model = {config: {max_position_embeddings: 32768}};
  generate.tokenizer = {
    apply_chat_template() { return {size: 20}; },
    encode(text) { return [text.trim() === 'None' ? 3 : 1]; },
  };
  const result = await route({...task, candidates: [ready, unavailable]}, () => {}, async () => generate);
  assert.equal(result.agentId, 'ready');
});
