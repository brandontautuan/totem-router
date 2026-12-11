import assert from 'node:assert/strict';
import test from 'node:test';
import {eligibleCandidates, parseDecision, route} from '../deploy/huggingface/router.mjs';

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

test('the browser uses the eligible roster and checks the model decision', async () => {
  const generate = async messages => {
    assert.deepEqual(JSON.parse(messages[1].content).candidates, [ready]);
    return [{generated_text: [{role: 'assistant', content: '{"agentId":"ready","reason":"Can translate."}'}]}];
  };
  generate.model = {config: {max_position_embeddings: 32768}};
  generate.tokenizer = {apply_chat_template() { return {size: 20}; }};
  const result = await route({...task, candidates: [ready, unavailable]}, () => {}, async () => generate);
  assert.equal(result.agentId, 'ready');
  assert.throws(() => parseDecision('{"agentId":"off","reason":"Offline."}', [ready]), /valid decision/);
  assert.throws(() => parseDecision('other text', [ready]), /valid decision/);
});
