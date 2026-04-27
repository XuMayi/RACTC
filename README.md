<!--
<script src="https://polyfill.io/v3/polyfill.min.js?features=es6"></script>
<script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
-->
# RACTC

## Usage

We incorporate the training and evaluation of RACTC in the train_node_chi.py/train_edge_chi.py. 

Due to the large size of the raw data, we have temporarily not uploaded the unprocessed raw data. 

Please unzip final_chi20.zip and final_nyc19.zip firstly. Then just run it as below. 

#### Run on the Chicago dataset: 

```
CUDA_VISIBLE_DEVICES=0 python train_node_chi.py --seed 42  --a 0.2 --num_clusters 10 
```

```
CUDA_VISIBLE_DEVICES=0 python train_edge_chi.py --seed 42  --a 0.01 --num_clusters 10 
```

#### Run on the New York dataset:

```
CUDA_VISIBLE_DEVICES=0 python train_node_nyc.py --seed 42 --a 0.04 --num_clusters 5
```

```
CUDA_VISIBLE_DEVICES=0 python train_edge_nyc.py --seed 42  --a 0.01 --num_clusters 5   
```

## The Additional Collection Process of the Datasets

In this work, we study urban dynamics at the census tract level.

Information on census tracts and their corresponding geographic boundaries is available through the US Census Bureau survey. Each predetermined census tract is treated as a region.
We use the GPS coordinates to compute the distance between two region nodes.

We then extract the geospatial data including categories of points of interest and road networks from the OpenStreetMap platform, and use the POI category information as regions' nominal attributes.

For the $i_{th}$ region, if it has the $j_{th}$ POI category attribute, the entry $a_{ij}$ in the region attribute matrix is set to 1, and 0 otherwise. For the $i_{th}$ and $j_{th}$ region, the entry $d_{ij}$ in the region distance matrix is computed using the Haversine formula:

$$
d_{ij} = 2R \arcsin\left(\sqrt{\sin^2\left(\frac{lat_j - lat_i}{2}\right) + \cos(lat_j) \cos(lat_i) \sin^2\left(\frac{lon_j - lon_i}{2}\right)}\right)
$$

where $R$ is the radius and $lat$ and $lon$ denote the latitude and longitude.


## Supplement Case Study

<div style="display: flex; justify-content: center;">
  <table>
    <tr>
      <td align="center">
        <img src="case/fig_1_a.png" alt="traffic flow heatmaps 24 dest test" width="400"/>
        <br>
        <em>(a)</em>
      </td>
      <td align="center">
        <img src="case/fig_1_b.png" alt="Fig. 2 (b)" width="400"/>
        <br>
        <em>(b)</em>
      </td>
    </tr>
  </table>
</div>

Figure 1.  Visualization of the first (a) and the second (b) competitive relationship. In Fig. 1(b), the red box with a $r_n$ denotes the region's index. The directional edge denotes a flow from the start point to the end point, and the number on the egde is the volume of the flow. Note the red and yellow edges denote the flow from the business region to the recreational and catering regions, and that to the residential regions, respectively.

Fig. 1 (a) shows the first competitive relationship between two neighboring regions 17 and 31. Two neighboring regions 17 and 31 provide catering services, where 17 has 1 restaurant and 1 food court and 31 has 2 restaurants and 3 fast foods. As can be seen, both 17 and 31 have very similar in-flow trends on March 24, 2019, showing that they are competing the out flows at about 12.a.m. and 5 p.m., i.e., the first type competitive relationship.

Fig. 1 (b) shows the second competitive relationship between region 2 and catering and recreational regions (9, 12, 17, 27, 31) and that between region 2 and residential regions (20, 26) at 10 p.m. The region 2 is the financial district with 16 offices, 12 commercial buildings, and 1 stock exchange. Similar to regions 17, and 31, regions 9, 12, 27 also contain a number of recreational and catering services like night pubs and bars. Table 1 presents the list of regions. It can be seen from Fig.1(b), after work, some of business persons in the region 2 like to go to bars and restaurants for relaxation, and some of them go back to home, and thus these destinations form the second competitive relationship.


<center><strong>Table 1 The list of the regions</strong></center>

| Region Index | Region Name | Main Nominal Attributes |
|--------------|---------------------------------|-----------------------------------------------------------------------------------------------------------------|
| 2 | Financial District-Battery Park City | 16 offices, 12 commercial buildings, 1 stock_exchange |
| 9 | Chelsea-Hudson Yards | 3 theaters, 20 pitches, 1 events venue, 2 cinemas, 1 pub, 1 bar |
| 12 | Midtown-Times Square | 38 theaters, 2 cinemas, 1 sports centre, 2 bars, 3 pubs, 3 pitches, 2 playgrounds |
| 17 | SoHo-Little Italy-Hudson Square | 1 restaurant, 1 food court |
| 20 | Murray Hill-Kips Bay | 114 apartments, 2 residential buildings |
| 26 | East Midtown-Turtle Bay | 80 apartments, 1 house, 1 residential building |
| 27 | Midtown South-Flatiron-Union Square | 1 stadium, 2 playgrounds, 2 pitches, 1 bar, 1 pub |
| 31 | Tribeca-Civic Center | 2 restaurants, 3 fast foods |
