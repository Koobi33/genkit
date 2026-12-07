/**
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import { AnthropicVertex } from '@anthropic-ai/vertex-sdk';
import { MistralGoogleCloud } from '@mistralai/mistralai-gcp';
import * as assert from 'assert';
import type { GenerateRequest } from 'genkit';
import { GoogleAuth } from 'google-auth-library';
import { afterEach, describe, it } from 'node:test';
import type OpenAI from 'openai';
import * as sinon from 'sinon';
import { defineModel as defineAnthropicModel } from '../../../src/modelgarden/v2/anthropic';
import { model as llamaModel } from '../../../src/modelgarden/v2/llama';
import { defineModel as defineMistralModel } from '../../../src/modelgarden/v2/mistral';
import { defineOpenaiCompatibleModel } from '../../../src/modelgarden/v2/openai_compatibility';

const request: GenerateRequest = {
  messages: [{ role: 'user', content: [{ text: 'hi' }] }],
};
const clientOptions = { projectId: 'p', location: 'us-east5' } as any;

function stream(final: unknown, finalMethod: string) {
  return {
    async *[Symbol.asyncIterator]() {},
    [finalMethod]: async () => final,
  };
}

describe('Model Garden runners pass abortSignal to the SDK', () => {
  afterEach(() => sinon.restore());

  for (const streaming of [false, true]) {
    const mode = streaming ? 'streaming' : 'non-streaming';
    const runOptions = (signal: AbortSignal) => ({
      abortSignal: signal,
      onChunk: streaming ? () => {} : undefined,
    });

    it(`anthropic (${mode})`, async () => {
      const message = {
        id: 'm',
        type: 'message',
        role: 'assistant',
        model: 'x',
        content: [{ type: 'text', text: 'hi' }],
        stop_reason: 'end_turn',
        usage: { input_tokens: 1, output_tokens: 1 },
      };
      // AnthropicVertex resolves Google credentials as soon as it is created.
      sinon
        .stub(GoogleAuth.prototype, 'getClient')
        .resolves({ getRequestHeaders: async () => ({}) } as any);
      const messages = Object.getPrototypeOf(
        new AnthropicVertex({ region: 'r', projectId: 'p', accessToken: 't' })
          .messages
      );
      const create = sinon.stub(messages, 'create').resolves(message);
      const streamStub = sinon
        .stub(messages, 'stream')
        .returns(stream(message, 'finalMessage'));
      const controller = new AbortController();

      await defineAnthropicModel('claude-sonnet-4-6', clientOptions).run(
        request,
        runOptions(controller.signal)
      );

      const call = streaming ? streamStub : create;
      assert.strictEqual(call.callCount, 1);
      assert.strictEqual(call.firstCall.args[1]?.signal, controller.signal);
    });

    it(`mistral (${mode})`, async () => {
      const response = {
        id: 'm',
        object: 'chat.completion',
        model: 'x',
        created: 0,
        usage: { promptTokens: 1, completionTokens: 1, totalTokens: 2 },
        choices: [
          {
            index: 0,
            finishReason: 'stop',
            message: { role: 'assistant', content: 'hi' },
          },
        ],
      };
      const chat = Object.getPrototypeOf(
        new MistralGoogleCloud({ region: 'r', projectId: 'p' }).chat
      );
      const complete = sinon.stub(chat, 'complete').resolves(response);
      const streamStub = sinon
        .stub(chat, 'stream')
        .resolves(stream(undefined, 'unused'));
      const controller = new AbortController();

      await defineMistralModel('mistral-small-2503', clientOptions).run(
        request,
        runOptions(controller.signal)
      );

      const calls = [...complete.getCalls(), ...streamStub.getCalls()];
      assert.strictEqual(streamStub.callCount, streaming ? 1 : 0);
      for (const c of calls) {
        assert.strictEqual(c.args[1]?.fetchOptions?.signal, controller.signal);
        assert.ok(c.args[1]?.fetchOptions?.headers?.['X-Goog-Api-Client']);
      }
    });

    it(`llama / openai compatible (${mode})`, async () => {
      const completion = {
        id: 'm',
        object: 'chat.completion',
        model: 'x',
        created: 0,
        choices: [
          {
            index: 0,
            finish_reason: 'stop',
            message: { role: 'assistant', content: 'hi' },
          },
        ],
      };
      const create = sinon.stub().resolves(completion);
      const streamStub = sinon
        .stub()
        .returns(stream(completion, 'finalChatCompletion'));
      const client = {
        chat: { completions: { create } },
        beta: { chat: { completions: { stream: streamStub } } },
      } as unknown as OpenAI;
      const controller = new AbortController();

      await defineOpenaiCompatibleModel(
        llamaModel('meta/llama-4-maverick-17b-128e-instruct-maas'),
        async () => client
      ).run(request, runOptions(controller.signal));

      const call = streaming ? streamStub : create;
      assert.strictEqual(call.callCount, 1);
      assert.strictEqual(call.firstCall.args[1]?.signal, controller.signal);
    });
  }
});
