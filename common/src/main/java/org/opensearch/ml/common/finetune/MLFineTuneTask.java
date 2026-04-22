/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.ml.common.finetune;

import static org.opensearch.core.xcontent.XContentParserUtils.ensureExpectedToken;
import static org.opensearch.ml.common.CommonValue.TENANT_ID_FIELD;

import java.io.IOException;
import java.time.Instant;

import org.opensearch.core.common.io.stream.StreamInput;
import org.opensearch.core.common.io.stream.StreamOutput;
import org.opensearch.core.common.io.stream.Writeable;
import org.opensearch.core.xcontent.ToXContentObject;
import org.opensearch.core.xcontent.XContentBuilder;
import org.opensearch.core.xcontent.XContentParser;
import org.opensearch.ml.common.MLTaskState;

import lombok.Builder;
import lombok.EqualsAndHashCode;
import lombok.Getter;
import lombok.Setter;

@Getter
@EqualsAndHashCode
public class MLFineTuneTask implements ToXContentObject, Writeable {

    public static final String TASK_ID_FIELD = "task_id";
    public static final String INDEX_ID_FIELD = "index_id";
    public static final String MODEL_ID_FIELD = "model_id";
    public static final String TASK_TYPE_FIELD = "task_type";
    public static final String STATE_FIELD = "state";
    public static final String INDEX_NAME_FIELD = "index_name";
    public static final String FIELD_NAME_FIELD = "field_name";
    public static final String CREATE_TIME_FIELD = "create_time";
    public static final String LAST_UPDATE_TIME_FIELD = "last_update_time";
    public static final String ERROR_FIELD = "error";

    @Setter
    private String taskId;
    private final String indexId;
    private final String modelId;
    private final MLFineTuneTaskType taskType;
    @Setter
    private MLTaskState state;
    private final String indexName;
    private final String fieldName;
    private final Instant createTime;
    @Setter
    private Instant lastUpdateTime;
    @Setter
    private String error;
    private final String tenantId;

    @Builder(toBuilder = true)
    public MLFineTuneTask(
        String taskId,
        String indexId,
        String modelId,
        MLFineTuneTaskType taskType,
        MLTaskState state,
        String indexName,
        String fieldName,
        Instant createTime,
        Instant lastUpdateTime,
        String error,
        String tenantId
    ) {
        this.taskId = taskId;
        this.indexId = indexId;
        this.modelId = modelId;
        this.taskType = taskType;
        this.state = state;
        this.indexName = indexName;
        this.fieldName = fieldName;
        this.createTime = createTime;
        this.lastUpdateTime = lastUpdateTime;
        this.error = error;
        this.tenantId = tenantId;
    }

    public MLFineTuneTask(StreamInput input) throws IOException {
        this.taskId = input.readOptionalString();
        this.indexId = input.readOptionalString();
        this.modelId = input.readOptionalString();
        this.taskType = input.readBoolean() ? input.readEnum(MLFineTuneTaskType.class) : null;
        this.state = input.readBoolean() ? input.readEnum(MLTaskState.class) : null;
        this.indexName = input.readOptionalString();
        this.fieldName = input.readOptionalString();
        this.createTime = input.readOptionalInstant();
        this.lastUpdateTime = input.readOptionalInstant();
        this.error = input.readOptionalString();
        this.tenantId = input.readOptionalString();
    }

    @Override
    public void writeTo(StreamOutput out) throws IOException {
        out.writeOptionalString(taskId);
        out.writeOptionalString(indexId);
        out.writeOptionalString(modelId);
        if (taskType != null) {
            out.writeBoolean(true);
            out.writeEnum(taskType);
        } else {
            out.writeBoolean(false);
        }
        if (state != null) {
            out.writeBoolean(true);
            out.writeEnum(state);
        } else {
            out.writeBoolean(false);
        }
        out.writeOptionalString(indexName);
        out.writeOptionalString(fieldName);
        out.writeOptionalInstant(createTime);
        out.writeOptionalInstant(lastUpdateTime);
        out.writeOptionalString(error);
        out.writeOptionalString(tenantId);
    }

    @Override
    public XContentBuilder toXContent(XContentBuilder xContentBuilder, Params params) throws IOException {
        XContentBuilder builder = xContentBuilder.startObject();
        if (taskId != null) {
            builder.field(TASK_ID_FIELD, taskId);
        }
        if (indexId != null) {
            builder.field(INDEX_ID_FIELD, indexId);
        }
        if (modelId != null) {
            builder.field(MODEL_ID_FIELD, modelId);
        }
        if (taskType != null) {
            builder.field(TASK_TYPE_FIELD, taskType);
        }
        if (state != null) {
            builder.field(STATE_FIELD, state);
        }
        if (indexName != null) {
            builder.field(INDEX_NAME_FIELD, indexName);
        }
        if (fieldName != null) {
            builder.field(FIELD_NAME_FIELD, fieldName);
        }
        if (createTime != null) {
            builder.field(CREATE_TIME_FIELD, createTime.toEpochMilli());
        }
        if (lastUpdateTime != null) {
            builder.field(LAST_UPDATE_TIME_FIELD, lastUpdateTime.toEpochMilli());
        }
        if (error != null) {
            builder.field(ERROR_FIELD, error);
        }
        if (tenantId != null) {
            builder.field(TENANT_ID_FIELD, tenantId);
        }
        return builder.endObject();
    }

    public static MLFineTuneTask fromStream(StreamInput in) throws IOException {
        return new MLFineTuneTask(in);
    }

    public static MLFineTuneTask parse(XContentParser parser) throws IOException {
        String taskId = null;
        String indexId = null;
        String modelId = null;
        MLFineTuneTaskType taskType = null;
        MLTaskState state = null;
        String indexName = null;
        String fieldName = null;
        Instant createTime = null;
        Instant lastUpdateTime = null;
        String error = null;
        String tenantId = null;

        ensureExpectedToken(XContentParser.Token.START_OBJECT, parser.currentToken(), parser);
        while (parser.nextToken() != XContentParser.Token.END_OBJECT) {
            String name = parser.currentName();
            parser.nextToken();

            switch (name) {
                case TASK_ID_FIELD:
                    taskId = parser.text();
                    break;
                case INDEX_ID_FIELD:
                    indexId = parser.text();
                    break;
                case MODEL_ID_FIELD:
                    modelId = parser.text();
                    break;
                case TASK_TYPE_FIELD:
                    taskType = MLFineTuneTaskType.valueOf(parser.text());
                    break;
                case STATE_FIELD:
                    state = MLTaskState.valueOf(parser.text());
                    break;
                case INDEX_NAME_FIELD:
                    indexName = parser.text();
                    break;
                case FIELD_NAME_FIELD:
                    fieldName = parser.text();
                    break;
                case CREATE_TIME_FIELD:
                    if (parser.currentToken() == XContentParser.Token.VALUE_NUMBER) {
                        createTime = Instant.ofEpochMilli(parser.longValue());
                    } else {
                        createTime = Instant.parse(parser.text());
                    }
                    break;
                case LAST_UPDATE_TIME_FIELD:
                    if (parser.currentToken() == XContentParser.Token.VALUE_NUMBER) {
                        lastUpdateTime = Instant.ofEpochMilli(parser.longValue());
                    } else {
                        lastUpdateTime = Instant.parse(parser.text());
                    }
                    break;
                case ERROR_FIELD:
                    error = parser.text();
                    break;
                case TENANT_ID_FIELD:
                    tenantId = parser.textOrNull();
                    break;
                default:
                    parser.skipChildren();
                    break;
            }
        }
        return MLFineTuneTask
            .builder()
            .taskId(taskId)
            .indexId(indexId)
            .modelId(modelId)
            .taskType(taskType)
            .state(state)
            .indexName(indexName)
            .fieldName(fieldName)
            .createTime(createTime)
            .lastUpdateTime(lastUpdateTime)
            .error(error)
            .tenantId(tenantId)
            .build();
    }
}
