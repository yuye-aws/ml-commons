/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.ml.common.transport.finetune;

import static org.opensearch.action.ValidateActions.addValidationError;
import static org.opensearch.ml.common.finetune.MLFineTuneTask.ERROR_FIELD;
import static org.opensearch.ml.common.finetune.MLFineTuneTask.STATE_FIELD;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.UncheckedIOException;

import org.opensearch.action.ActionRequest;
import org.opensearch.action.ActionRequestValidationException;
import org.opensearch.core.common.io.stream.InputStreamStreamInput;
import org.opensearch.core.common.io.stream.OutputStreamStreamOutput;
import org.opensearch.core.common.io.stream.StreamInput;
import org.opensearch.core.common.io.stream.StreamOutput;
import org.opensearch.core.xcontent.XContentParser;
import org.opensearch.ml.common.MLTaskState;

import lombok.Builder;
import lombok.Getter;

@Getter
public class MLFineTuneTaskUpdateRequest extends ActionRequest {

    String taskId;
    String tenantId;
    MLTaskState state;
    String error;

    @Builder
    public MLFineTuneTaskUpdateRequest(String taskId, String tenantId, MLTaskState state, String error) {
        this.taskId = taskId;
        this.tenantId = tenantId;
        this.state = state;
        this.error = error;
    }

    public MLFineTuneTaskUpdateRequest(StreamInput in) throws IOException {
        super(in);
        this.taskId = in.readString();
        this.tenantId = in.readOptionalString();
        if (in.readBoolean()) {
            this.state = in.readEnum(MLTaskState.class);
        }
        this.error = in.readOptionalString();
    }

    @Override
    public void writeTo(StreamOutput out) throws IOException {
        super.writeTo(out);
        out.writeString(this.taskId);
        out.writeOptionalString(tenantId);
        if (state != null) {
            out.writeBoolean(true);
            out.writeEnum(state);
        } else {
            out.writeBoolean(false);
        }
        out.writeOptionalString(error);
    }

    @Override
    public ActionRequestValidationException validate() {
        ActionRequestValidationException exception = null;

        if (this.taskId == null) {
            exception = addValidationError("ML fine tune task id can't be null", exception);
        }

        if (this.state == null && this.error == null) {
            exception = addValidationError("Update content can't be empty, at least one of state or error must be provided", exception);
        }

        return exception;
    }

    public static MLFineTuneTaskUpdateRequest parse(XContentParser parser, String taskId, String tenantId) throws IOException {
        MLTaskState state = null;
        String error = null;

        while (parser.nextToken() != XContentParser.Token.END_OBJECT) {
            String fieldName = parser.currentName();
            parser.nextToken();

            switch (fieldName) {
                case STATE_FIELD:
                    state = MLTaskState.valueOf(parser.text());
                    break;
                case ERROR_FIELD:
                    error = parser.text();
                    break;
                default:
                    parser.skipChildren();
                    break;
            }
        }

        return MLFineTuneTaskUpdateRequest.builder().taskId(taskId).tenantId(tenantId).state(state).error(error).build();
    }

    public static MLFineTuneTaskUpdateRequest fromActionRequest(ActionRequest actionRequest) {
        if (actionRequest instanceof MLFineTuneTaskUpdateRequest) {
            return (MLFineTuneTaskUpdateRequest) actionRequest;
        }

        try (ByteArrayOutputStream baos = new ByteArrayOutputStream(); OutputStreamStreamOutput osso = new OutputStreamStreamOutput(baos)) {
            actionRequest.writeTo(osso);
            try (StreamInput input = new InputStreamStreamInput(new ByteArrayInputStream(baos.toByteArray()))) {
                return new MLFineTuneTaskUpdateRequest(input);
            }
        } catch (IOException e) {
            throw new UncheckedIOException("failed to parse ActionRequest into MLFineTuneTaskUpdateRequest", e);
        }
    }
}
