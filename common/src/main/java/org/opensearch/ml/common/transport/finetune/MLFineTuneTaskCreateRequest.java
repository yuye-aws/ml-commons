/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.ml.common.transport.finetune;

import static org.opensearch.action.ValidateActions.addValidationError;
import static org.opensearch.ml.common.finetune.MLFineTuneTask.FIELD_NAME_FIELD;
import static org.opensearch.ml.common.finetune.MLFineTuneTask.INDEX_ID_FIELD;
import static org.opensearch.ml.common.finetune.MLFineTuneTask.INDEX_NAME_FIELD;
import static org.opensearch.ml.common.finetune.MLFineTuneTask.MODEL_ID_FIELD;
import static org.opensearch.ml.common.finetune.MLFineTuneTask.TASK_TYPE_FIELD;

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
import org.opensearch.ml.common.finetune.MLFineTuneTaskType;

import lombok.Builder;
import lombok.Getter;

@Getter
public class MLFineTuneTaskCreateRequest extends ActionRequest {

    String tenantId;
    MLFineTuneTaskType taskType;
    String indexName;
    String indexId;
    String fieldName;
    String modelId;

    @Builder
    public MLFineTuneTaskCreateRequest(
        String tenantId,
        MLFineTuneTaskType taskType,
        String indexName,
        String indexId,
        String fieldName,
        String modelId
    ) {
        this.tenantId = tenantId;
        this.taskType = taskType;
        this.indexName = indexName;
        this.indexId = indexId;
        this.fieldName = fieldName;
        this.modelId = modelId;
    }

    public MLFineTuneTaskCreateRequest(StreamInput in) throws IOException {
        super(in);
        this.tenantId = in.readOptionalString();
        if (in.readBoolean()) {
            this.taskType = in.readEnum(MLFineTuneTaskType.class);
        }
        this.indexName = in.readOptionalString();
        this.indexId = in.readOptionalString();
        this.fieldName = in.readOptionalString();
        this.modelId = in.readOptionalString();
    }

    @Override
    public void writeTo(StreamOutput out) throws IOException {
        super.writeTo(out);
        out.writeOptionalString(tenantId);
        if (taskType != null) {
            out.writeBoolean(true);
            out.writeEnum(taskType);
        } else {
            out.writeBoolean(false);
        }
        out.writeOptionalString(indexName);
        out.writeOptionalString(indexId);
        out.writeOptionalString(fieldName);
        out.writeOptionalString(modelId);
    }

    @Override
    public ActionRequestValidationException validate() {
        ActionRequestValidationException exception = null;

        if (this.taskType == null) {
            exception = addValidationError("task_type is required", exception);
        }
        if (this.indexName == null) {
            exception = addValidationError("index_name is required", exception);
        }
        if (this.indexId == null) {
            exception = addValidationError("index_id is required", exception);
        }
        if (this.fieldName == null) {
            exception = addValidationError("field_name is required", exception);
        }

        return exception;
    }

    public static MLFineTuneTaskCreateRequest parse(XContentParser parser, String tenantId) throws IOException {
        MLFineTuneTaskType taskType = null;
        String indexName = null;
        String indexId = null;
        String fieldName = null;
        String modelId = null;

        while (parser.nextToken() != XContentParser.Token.END_OBJECT) {
            String name = parser.currentName();
            parser.nextToken();

            switch (name) {
                case TASK_TYPE_FIELD:
                    taskType = MLFineTuneTaskType.valueOf(parser.text());
                    break;
                case INDEX_NAME_FIELD:
                    indexName = parser.text();
                    break;
                case INDEX_ID_FIELD:
                    indexId = parser.text();
                    break;
                case FIELD_NAME_FIELD:
                    fieldName = parser.text();
                    break;
                case MODEL_ID_FIELD:
                    modelId = parser.text();
                    break;
                default:
                    parser.skipChildren();
                    break;
            }
        }

        return MLFineTuneTaskCreateRequest
            .builder()
            .tenantId(tenantId)
            .taskType(taskType)
            .indexName(indexName)
            .indexId(indexId)
            .fieldName(fieldName)
            .modelId(modelId)
            .build();
    }

    public static MLFineTuneTaskCreateRequest fromActionRequest(ActionRequest actionRequest) {
        if (actionRequest instanceof MLFineTuneTaskCreateRequest) {
            return (MLFineTuneTaskCreateRequest) actionRequest;
        }

        try (ByteArrayOutputStream baos = new ByteArrayOutputStream(); OutputStreamStreamOutput osso = new OutputStreamStreamOutput(baos)) {
            actionRequest.writeTo(osso);
            try (StreamInput input = new InputStreamStreamInput(new ByteArrayInputStream(baos.toByteArray()))) {
                return new MLFineTuneTaskCreateRequest(input);
            }
        } catch (IOException e) {
            throw new UncheckedIOException("failed to parse ActionRequest into MLFineTuneTaskCreateRequest", e);
        }
    }
}
