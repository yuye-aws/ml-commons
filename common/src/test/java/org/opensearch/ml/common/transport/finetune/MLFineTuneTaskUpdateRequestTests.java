/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.ml.common.transport.finetune;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotSame;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertSame;
import static org.junit.Assert.assertTrue;

import java.io.IOException;
import java.io.UncheckedIOException;

import org.junit.Before;
import org.junit.Test;
import org.opensearch.action.ActionRequest;
import org.opensearch.action.ActionRequestValidationException;
import org.opensearch.common.io.stream.BytesStreamOutput;
import org.opensearch.common.xcontent.XContentType;
import org.opensearch.core.common.io.stream.StreamOutput;
import org.opensearch.core.xcontent.NamedXContentRegistry;
import org.opensearch.core.xcontent.XContentParser;
import org.opensearch.ml.common.MLTaskState;

public class MLFineTuneTaskUpdateRequestTests {
    private String taskId;
    private MLTaskState state;
    private MLFineTuneTaskUpdateRequest updateRequest;

    @Before
    public void setUp() {
        taskId = "test_task_id";
        state = MLTaskState.COMPLETED;
        updateRequest = MLFineTuneTaskUpdateRequest.builder().taskId(taskId).tenantId("test_tenant").state(state).build();
    }

    @Test
    public void writeTo_Success() throws IOException {
        BytesStreamOutput bytesStreamOutput = new BytesStreamOutput();
        updateRequest.writeTo(bytesStreamOutput);
        MLFineTuneTaskUpdateRequest parsedRequest = new MLFineTuneTaskUpdateRequest(bytesStreamOutput.bytes().streamInput());
        assertEquals(taskId, parsedRequest.getTaskId());
        assertEquals("test_tenant", parsedRequest.getTenantId());
        assertEquals(state, parsedRequest.getState());
        assertNull(parsedRequest.getError());
    }

    @Test
    public void writeTo_WithError_Success() throws IOException {
        MLFineTuneTaskUpdateRequest request = MLFineTuneTaskUpdateRequest
            .builder()
            .taskId(taskId)
            .tenantId("test_tenant")
            .state(MLTaskState.FAILED)
            .error("something went wrong")
            .build();
        BytesStreamOutput bytesStreamOutput = new BytesStreamOutput();
        request.writeTo(bytesStreamOutput);
        MLFineTuneTaskUpdateRequest parsedRequest = new MLFineTuneTaskUpdateRequest(bytesStreamOutput.bytes().streamInput());
        assertEquals(taskId, parsedRequest.getTaskId());
        assertEquals(MLTaskState.FAILED, parsedRequest.getState());
        assertEquals("something went wrong", parsedRequest.getError());
    }

    @Test
    public void writeTo_NullState_Success() throws IOException {
        MLFineTuneTaskUpdateRequest request = MLFineTuneTaskUpdateRequest.builder().taskId(taskId).error("some error").build();
        BytesStreamOutput bytesStreamOutput = new BytesStreamOutput();
        request.writeTo(bytesStreamOutput);
        MLFineTuneTaskUpdateRequest parsedRequest = new MLFineTuneTaskUpdateRequest(bytesStreamOutput.bytes().streamInput());
        assertEquals(taskId, parsedRequest.getTaskId());
        assertNull(parsedRequest.getState());
        assertEquals("some error", parsedRequest.getError());
    }

    @Test
    public void validate_Success() {
        assertNull(updateRequest.validate());
    }

    @Test
    public void validate_Exception_NullTaskId() {
        MLFineTuneTaskUpdateRequest request = MLFineTuneTaskUpdateRequest.builder().state(MLTaskState.COMPLETED).build();
        ActionRequestValidationException exception = request.validate();
        assertEquals("Validation Failed: 1: ML fine tune task id can't be null;", exception.getMessage());
    }

    @Test
    public void validate_Exception_EmptyContent() {
        MLFineTuneTaskUpdateRequest request = MLFineTuneTaskUpdateRequest.builder().taskId(taskId).build();
        ActionRequestValidationException exception = request.validate();
        assertEquals(
            "Validation Failed: 1: Update content can't be empty, at least one of state or error must be provided;",
            exception.getMessage()
        );
    }

    @Test
    public void validate_Exception_NullTaskIdAndEmptyContent() {
        MLFineTuneTaskUpdateRequest request = MLFineTuneTaskUpdateRequest.builder().build();
        ActionRequestValidationException exception = request.validate();
        assertTrue(exception.getMessage().contains("ML fine tune task id can't be null"));
        assertTrue(exception.getMessage().contains("at least one of state or error must be provided"));
    }

    @Test
    public void parse_Success() throws IOException {
        String jsonStr = "{\"state\":\"COMPLETED\",\"error\":\"test error\"}";
        XContentParser parser = XContentType.JSON.xContent().createParser(NamedXContentRegistry.EMPTY, null, jsonStr);
        parser.nextToken();
        MLFineTuneTaskUpdateRequest parsedRequest = MLFineTuneTaskUpdateRequest.parse(parser, taskId, "test_tenant");
        assertEquals(taskId, parsedRequest.getTaskId());
        assertEquals("test_tenant", parsedRequest.getTenantId());
        assertEquals(MLTaskState.COMPLETED, parsedRequest.getState());
        assertEquals("test error", parsedRequest.getError());
    }

    @Test
    public void parse_StateOnly_Success() throws IOException {
        String jsonStr = "{\"state\":\"RUNNING\"}";
        XContentParser parser = XContentType.JSON.xContent().createParser(NamedXContentRegistry.EMPTY, null, jsonStr);
        parser.nextToken();
        MLFineTuneTaskUpdateRequest parsedRequest = MLFineTuneTaskUpdateRequest.parse(parser, taskId, null);
        assertEquals(taskId, parsedRequest.getTaskId());
        assertNull(parsedRequest.getTenantId());
        assertEquals(MLTaskState.RUNNING, parsedRequest.getState());
        assertNull(parsedRequest.getError());
    }

    @Test
    public void fromActionRequest_Success() {
        assertSame(MLFineTuneTaskUpdateRequest.fromActionRequest(updateRequest), updateRequest);
    }

    @Test
    public void fromActionRequest_Success_fromActionRequest() {
        ActionRequest actionRequest = new ActionRequest() {
            @Override
            public ActionRequestValidationException validate() {
                return null;
            }

            @Override
            public void writeTo(StreamOutput out) throws IOException {
                updateRequest.writeTo(out);
            }
        };
        MLFineTuneTaskUpdateRequest request = MLFineTuneTaskUpdateRequest.fromActionRequest(actionRequest);
        assertNotSame(request, updateRequest);
        assertEquals(updateRequest.getTaskId(), request.getTaskId());
        assertEquals(updateRequest.getTenantId(), request.getTenantId());
        assertEquals(updateRequest.getState(), request.getState());
    }

    @Test(expected = UncheckedIOException.class)
    public void fromActionRequest_IOException() {
        ActionRequest actionRequest = new ActionRequest() {
            @Override
            public ActionRequestValidationException validate() {
                return null;
            }

            @Override
            public void writeTo(StreamOutput out) throws IOException {
                throw new IOException();
            }
        };
        MLFineTuneTaskUpdateRequest.fromActionRequest(actionRequest);
    }
}
