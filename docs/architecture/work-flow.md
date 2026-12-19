
# Preprocesing
```mermaid
flowchart TD
    A[Raw auth.txt] --> B[Data preprocessing]
    B --> C[Vocabulary]
    B --> D[Temporal graphs]
    C --> E[training_graphs.pt]
    D --> E
    E --> F[GPU training from scratch]
    F --> G[New model.pt]
    G --> H[Anomaly detection]
    H --> I[DBSCAN clustering]
```

# Deepcase CORE
```mermaid
flowchart LR
    A[Previous authentication events] --> B[GRU]
    C[Historical host graph] --> D[GNN]
    B --> E[Attention decoder]
    D --> E
    E --> F[Probability distribution]
    F --> G[Compare with observed event]
    G --> H[Anomaly score]
```
# Deepcase 
```mermaid
flowchart TD
    A[Raw auth.txt] --> B[Preprocessing]
    B --> C[Temporal host graphs]
    C --> D[GRU + GraphSAGE]
    D --> E[Attention encoder-decoder]
    E --> F[Event prediction probability]
    F --> G[Anomaly score]
    G --> H{Above calibrated threshold?}
    H -->|No| I[Unflagged event]
    H -->|Yes| J[Suspicious event]
    J --> K[DBSCAN interpreter]
    K --> L[Similar event clusters]
    K --> M[Isolated anomalies]
```



# Deepcase 

Historical authentication events
              ↓
      GRU + GNN + Decoder
              ↓
     Predicted probability
              ↓
        NLL = -ln(P)
              ↓
      NLL > 2.99445?
         ↙        ↘
       Yes         No
        ↓           ↓
   Suspicious    Unflagged
        ↓
      DBSCAN



# Deepcase original
```mermaid
flowchart TD
    A[All security events] --> B[Preprocessing]
    B --> C[Context Builder]
    C --> D[Attention Query]
    D --> E{Sufficient prediction confidence?}
    E -->|Yes| F[Attention-weighted context vectors]
    E -->|No| G[Manual analyst inspection]
    F --> H[DBSCAN clustering]
    H --> I[Similar event clusters]
    H --> J[Unclustered events]
    J --> G
    I --> K[Security analyst assigns risk levels]
    K --> L[Scored clusters]
    L --> M[Automatic assessment of future events]
```


#DeepCASE-X Anomaly score
```mermaid
flowchart TD
    A[Raw auth.txt] --> B[Preprocessing]
    B --> C[Temporal host graphs]

    C --> D[GRU temporal encoder]
    C --> E[GNN structural encoder]

    D --> F[Encoder-decoder with attention]
    E --> F

    F --> G[NLL anomaly scoring]
    F --> H[Attention query]

    G --> I[Anomaly flag and priority]

    H --> J{Sufficient confidence?}

    J -->|Yes| K[Context representation]
    J -->|No| L[Manual review queue]

    K --> M[DBSCAN clustering]

    M --> N[Behavioral clusters]
    M --> O[Isolated events]

    O --> L

    N --> P[Analyst review interface]
    I --> P
    L --> P

    P --> Q[Assign security risk]
    Q --> R[Persist analyst decisions]

    R --> S[Automatic classification of similar future events]

    L --> M[Automatic assessment of future events]
```

